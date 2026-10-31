"""E4: which search setup finds the right passage? (doc 06 §3; docs/EVAL_HARNESS_DESIGN.md §9; owner: Joshua)

    python -m ota.eval.retrieval --config configs/eval_e4.yaml

Runs on a laptop's CPU, with no cluster and no language model. Each setup in ``configs/eval_e4.yaml`` (a piece
size and a search method) searches every question in the answer key (``data/eval/retrieval_gt.jsonl``, the S4
sentences), then the searches are scored:

- **The budget.** Every setup gets the same amount of text: pieces are kept in rank order until the next one would
  pass 1,200 Qwen3 tokens, always at least one. A fixed k would let bigger pieces inflate recall (project log row 42).
- **A hit.** A kept piece overlaps the question's gold passage in the same source (``checks.overlaps``).
- **The scores.** ``recall_at_budget`` (Wilson), ``mrr`` (bootstrap; the reciprocal rank of the first hit among the
  kept pieces, 0 if none), ``retrieval_latency_ms`` and its p95 (per question, with the index and models already
  loaded), and ``retrieved_tokens``, which shows how close each setup came to the budget.
- **The decision.** ``verdict`` applies the rule fixed in the config before any run: best recall among the setups
  within the latency budget, and setups within the margin of the best count as ties, so the faster one wins.

Each setup gets a run folder, ``results/runs/<date>_e4_<hash>/``, with ``config.yaml``, ``env.txt``, ``outputs.jsonl``
and ``metrics.json`` (paired against the baseline setup). There is no ``traces.jsonl``, since nothing calls a tool.
``outputs.jsonl`` keeps each question's top 20 pieces as ids, offsets and token counts, never their text (the manuals
aren't ours to publish). That also makes the scoring a separate step: ``--rescore`` scores the saved searches against
the key as it stands now, so a corrected gold passage needs no new search. A question whose wording or country
changed does, and is left out with a warning. The command also writes the table and the decision to
``results/e4_summary.md``.

Run again with the same pieces and key, a setup's finished folder is reused, so a stopped run carries on. The pieces
files must be the ones pinned in the config, because the answer key's offsets belong to that cut.
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import yaml

from ota import runs
from ota.eval import checks, score, sets, stats, table
from ota.retrieval import chunk, search
from ota.retrieval.search import EMBEDDING_MODEL

EXPERIMENT = "e4"
OUTPUTS = "outputs.jsonl"
PIECES_DIR = Path("data/processed")
SUMMARY = "e4_summary.md"
TOP_K = search.RERANK_CANDIDATES  # the most re-rank returns, so every method is searched to the same depth
SEED = 42  # recorded in config.yaml; a search draws nothing at random
TIE_TOLERANCE = 1e-9  # a recall exactly at the margin is a tie, whatever the float rounding does
NEEDED = ("baseline", "answer_key", "token_budget", "sizes", "methods", "pieces_sha256", "margins", "budgets")
FETCH_PIECES = "Copy the three chunks files from the Drive folder's sources/processed subfolder into data/processed/."


class RetrievalError(ValueError):
    """E4 can't run or be scored; the message says what to do."""


@dataclass(frozen=True)
class Setup:
    name: str
    method: str
    size: int
    embedder: str = EMBEDDING_MODEL


# --------------------------------------------------------------------- the config and the files
def setups(config: dict) -> list[Setup]:
    """Every size with every method, then the extra rows."""
    grid = [Setup(f"{method}-{size}", method, size) for size in config["sizes"] for method in config["methods"]]
    return grid + [Setup(name, **extra) for name, extra in (config.get("extra_setups") or {}).items()]


def load_config(path: str | Path) -> dict:
    """``configs/eval_e4.yaml``, checked."""
    try:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise RetrievalError(f"{path}: can't read the config ({err})") from None
    if not isinstance(config, dict):
        raise RetrievalError(f"{path}: the config must hold a mapping")
    missing = [key for key in NEEDED if key not in config]
    if missing:
        raise RetrievalError(f"{path}: missing {', '.join(missing)}")
    if config["baseline"] not in [setup.name for setup in setups(config)]:
        raise RetrievalError(f"{path}: the baseline {config['baseline']} isn't one of the setups")
    return config


def read_key(path: str | Path) -> list[dict]:
    """The answer key: one ``{"id", "query", "country", "gold_evidence"}`` per line."""
    try:
        items = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError as err:
        raise RetrievalError(f"{path}: the answer key can't be read ({err.strerror or err}); "
                             "build it with python -m ota.eval.build_sets") from None
    except ValueError as err:
        raise RetrievalError(f"{path}: the answer key isn't JSON lines ({err})") from None
    if not items:
        raise RetrievalError(f"{path}: the answer key has no questions")
    return items


def pieces_file(pieces_dir: Path, size: int) -> Path:
    return Path(pieces_dir) / f"chunks_{size}.jsonl"


def check_pieces(config: dict, pieces_dir: Path) -> None:
    """Stop unless every pieces file is the one the config pins: another cut gives wrong scores and no error."""
    for size, digest in config["pieces_sha256"].items():
        path = pieces_file(pieces_dir, size)
        if not path.is_file():
            raise RetrievalError(f"{path.as_posix()} isn't there. {FETCH_PIECES}")
        if runs.file_sha256(path) != digest:
            raise RetrievalError(f"{path.as_posix()} isn't the cut this experiment is fixed on. {FETCH_PIECES}")


def gold_outside(items: list[dict], pieces: list[dict]) -> list[str]:
    """The questions whose gold passage no piece their search may return overlaps, so no setup can find it."""
    lost = []
    for item in items:
        allowed = [piece for piece in pieces if piece["country"] is None or piece["country"] == item["country"]]
        if not any(checks.overlaps(piece, gold) for gold in item["gold_evidence"] for piece in allowed):
            lost.append(item["id"])
    return lost


# --------------------------------------------------------------------- searching
def _settings(setup: Setup) -> dict:
    """What a setup's search depends on. The token budget isn't here: it belongs to the scoring."""
    return {"variant": setup.name, "method": setup.method, "piece_size": setup.size, "embedder": setup.embedder,
            "reranker": search.RERANK_MODEL if setup.method == "rerank" else None, "top_k": TOP_K}


def search_questions(setup: Setup, index: search.Index, items: list[dict], tokens: dict[str, int]) -> list[dict]:
    """One line per question. One untimed search first, so the first question's time doesn't carry what the first
    search loads (the BM25 index, the cross-encoder)."""
    index.search(items[0]["query"], k=TOP_K, country=items[0]["country"], method=setup.method)
    lines = []
    for item in items:
        start = time.perf_counter()
        results = index.search(item["query"], k=TOP_K, country=item["country"], method=setup.method)
        latency_ms = (time.perf_counter() - start) * 1000
        retrieved = [{"chunk_id": piece["chunk_id"], "source_id": piece["source_id"], "char_start": piece["char_start"],
                      "char_end": piece["char_end"], "tokens": tokens[piece["chunk_id"]]} for piece in results]
        lines.append({"item_id": item["id"], "variant": setup.name, "query": item["query"], "country": item["country"],
                      "latency_ms": round(latency_ms, 2), "retrieved": retrieved})
    return lines


def _searched_folder(runs_dir: Path, digest: str) -> Path | None:
    """This setup's finished folder. ``outputs.jsonl`` is written whole and last, so its presence means finished."""
    found = sorted(folder for folder in Path(runs_dir).glob(f"*_{EXPERIMENT}_{digest}*") if (folder / OUTPUTS).is_file())
    return found[-1] if found else None


def _write_run(run_dir: Path, setup: Setup, lines: list[dict], key_path: Path, pieces_path: Path) -> None:
    run_dir.mkdir(parents=True)
    written = {"experiment": EXPERIMENT, **_settings(setup), "model": setup.embedder, "eval_set": key_path.stem,
               "eval_set_path": key_path.as_posix(), "pieces_file": pieces_path.as_posix(), "seed": SEED}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(written, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    runs.write_env(run_dir, {**runs.environment_info(), "hardware": f"{platform.node()}, CPU ({platform.processor() or platform.machine()})",
                             "embedding_model": setup.embedder, "pieces_sha256": runs.file_sha256(pieces_path),
                             "eval_set_sha256": runs.file_sha256(key_path)})
    sets.write_items(run_dir / OUTPUTS, lines)


def search_setups(config: dict, *, make_index: Callable[[Setup], search.Index], count_tokens: Callable[[str], int],
                  runs_dir: Path = runs.RUNS_DIR, pieces_dir: Path = PIECES_DIR, today: str | None = None,
                  say: Callable[[str], None] = functools.partial(print, flush=True)) -> list[Path]:
    """Every setup's run folder, searching only the setups that have none yet."""
    key_path = Path(config["answer_key"])
    items = read_key(key_path)
    tokens: dict[int, dict[str, int]] = {}
    folders = []
    for setup in setups(config):
        pieces_path = pieces_file(pieces_dir, setup.size)
        digest = runs.run_hash(_settings(setup), [key_path, pieces_path])
        folder = _searched_folder(runs_dir, digest)
        if folder is not None:
            say(f"{setup.name}: already searched, using {folder.as_posix()}")
            folders.append(folder)
            continue
        say(f"{setup.name}: loading")
        index = make_index(setup)
        if setup.size not in tokens:
            tokens[setup.size] = {piece["chunk_id"]: count_tokens(piece["text"]) for piece in index.chunks}
        start = time.perf_counter()
        lines = search_questions(setup, index, items, tokens[setup.size])
        folder = runs.choose_run(runs_dir, EXPERIMENT, digest, today=today or datetime.now().strftime("%Y%m%d"), resume=False).run_dir
        _write_run(folder, setup, lines, key_path, pieces_path)
        say(f"{setup.name}: {len(items)} questions in {time.perf_counter() - start:.0f} s")
        folders.append(folder)
    return folders


# --------------------------------------------------------------------- scoring
def kept_count(tokens: Sequence[int], budget: int) -> int:
    """How many pieces, in rank order, fit the budget. The first that doesn't fit ends it (a later, shorter piece
    isn't taken instead), and the first piece always counts."""
    total = kept = 0
    for count in tokens:
        total += count
        if total > budget and kept:
            break
        kept += 1
    return kept


def hit_rank(kept: list[dict], gold_evidence: list[dict]) -> int | None:
    """The rank, from 1, of the first kept piece on a gold passage; None if no kept piece is."""
    for rank, piece in enumerate(kept, 1):
        if any(checks.overlaps(piece, gold) for gold in gold_evidence):
            return rank
    return None


def score_run(run: score.Run, items: list[dict], budget: int) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Metric key -> {item_id: value}, and the questions the saved searches can't answer. Each scored question's
    outcome (``kept``, ``kept_tokens``, ``hit_rank``) is written onto its line in ``run.outputs``."""
    values: dict[str, dict[str, float]] = {key: {} for key in ("recall_at_budget", "mrr", "retrieval_latency_ms", "retrieved_tokens")}
    stale = []
    for item in items:
        line = run.outputs.get(item["id"])
        if line is None or line.get("query") != item["query"] or line.get("country") != item["country"]:
            stale.append(item["id"])
            continue
        retrieved = line["retrieved"]
        kept = retrieved[:kept_count([piece["tokens"] for piece in retrieved], budget)]
        rank = hit_rank(kept, item["gold_evidence"])
        kept_tokens = sum(piece["tokens"] for piece in kept)
        line.update(kept=len(kept), kept_tokens=kept_tokens, hit_rank=rank)
        values["recall_at_budget"][item["id"]] = float(rank is not None)
        values["mrr"][item["id"]] = 1 / rank if rank else 0.0
        values["retrieval_latency_ms"][item["id"]] = float(line["latency_ms"])
        values["retrieved_tokens"][item["id"]] = float(kept_tokens)
    return values, stale


def _mean(values: dict[str, float]) -> dict:
    return score._from_interval(stats.bootstrap_mean(list(values.values())))


def metrics_block(values: dict[str, dict[str, float]]) -> dict[str, dict]:
    """The numbers in ``metrics.json``, each with its 95% interval."""
    hits, latency = values["recall_at_budget"], values["retrieval_latency_ms"]
    return {"recall_at_budget": score._from_interval(stats.wilson(int(sum(hits.values())), len(hits))), "mrr": _mean(values["mrr"]),
            "retrieval_latency_ms": _mean(latency), "retrieval_latency_p95_ms": score._percentile_entry(list(latency.values()), 95),
            "retrieved_tokens": _mean(values["retrieved_tokens"])}


def _warnings(run: score.Run, items: list[dict], stale: list[str]) -> list[str]:
    found = []
    if stale:
        found.append(f"Left out, because the saved searches are for a different wording or country, or there are none "
                     f"(run the command without --rescore): {', '.join(stale)}.")
    pieces_path = Path(run.config.get("pieces_file", ""))
    if pieces_path.is_file():
        lost = gold_outside(items, search.read_pieces(pieces_path))
        if lost:
            found.append(f"No piece in {pieces_path.name} holds the gold passage of: {', '.join(lost)}.")
    return found


def report(folders: Sequence[Path], config: dict) -> list[dict]:
    """Score the saved searches against the key as it stands, and write each folder's ``metrics.json``.

    Returns the ``metrics.json`` dicts in the order of ``folders``. The outcome of each question goes back into
    ``outputs.jsonl``, and ``metrics.json`` is written last, as in every run folder.
    """
    key_path = Path(config["answer_key"])
    items = read_key(key_path)
    loaded = [score.load_run(folder) for folder in folders]
    scored = [score_run(run, items, config["token_budget"]) for run in loaded]
    for run, (values, _) in zip(loaded, scored):
        if not values["recall_at_budget"]:
            raise RetrievalError(f"{run.run_dir.as_posix()}: no question in {key_path.as_posix()} has a saved search; run the command without --rescore")
    positions = [i for i, run in enumerate(loaded) if run.config.get("variant") == config["baseline"]]
    if not positions:
        raise RetrievalError(f"no folder for the baseline {config['baseline']}")
    baseline, baseline_values = loaded[positions[0]], scored[positions[0]][0]

    results = []
    for run, (values, stale) in zip(loaded, scored):
        warnings = _warnings(run, items, stale)
        data = {"schema": score.SCHEMA, "run_id": run.run_dir.name, "kind": "eval", "experiment": EXPERIMENT.upper(),
                "variant": run.config.get("variant"), "model": run.config.get("model"), "eval_set": key_path.stem,
                "answer_key_sha256": runs.file_sha256(key_path), "token_budget": config["token_budget"],
                "n": len(values["recall_at_budget"]), "seed": run.config.get("seed"), "hardware": run.env.get("hardware"),
                "metrics": metrics_block(values)}
        if run is not baseline:
            block, dropped = score.paired_block(values, baseline_values, baseline.run_dir.name)
            data["baseline"] = baseline.run_dir.name
            data["paired_vs_baseline"] = block
            if dropped:
                warnings.append(f"The paired comparison dropped {dropped} questions that only one setup could score.")
        data["warnings"] = warnings
        sets.write_items(run.run_dir / OUTPUTS, run.outputs.values())
        runs.write_metrics(run.run_dir, data)
        results.append(data)
    return results


# --------------------------------------------------------------------- the decision
def _recall(result: dict) -> float:
    return result["metrics"]["recall_at_budget"]["value"]


def _p95(result: dict) -> float:
    return result["metrics"]["retrieval_latency_p95_ms"]["value"]


def ranking(results: list[dict], config: dict) -> list[dict]:
    """The setups within the latency budget, best first under the config's rule: those within the margin of the best
    recall by speed (p95), then the rest by recall. A latency over budget is a hard limit, so the measured p95 decides
    it, not its interval, and a setup over it can't set the best recall."""
    limit_ms = config["budgets"]["retrieval_latency_p95_s"] * 1000
    margin = config["margins"]["recall_at_budget"] + TIE_TOLERANCE
    inside = [result for result in results if _p95(result) <= limit_ms]
    if not inside:
        return []
    best = max(_recall(result) for result in inside)
    tied = [result for result in inside if best - _recall(result) <= margin]
    rest = [result for result in inside if best - _recall(result) > margin]
    return sorted(tied, key=_p95) + sorted(rest, key=lambda result: (-_recall(result), _p95(result)))


def verdict(results: list[dict], config: dict) -> str:
    """The pre-registered decision, in plain sentences."""
    limit = config["budgets"]["retrieval_latency_p95_s"]
    ranked = ranking(results, config)
    if not ranked:
        return f"E4: no setup stays within the {limit:g} s latency budget, so the rule picks none."
    winner, best = ranked[0], max(ranked, key=_recall)
    text = f"E4: {winner['variant']} wins with Recall@budget {_recall(winner):.1%} at p95 {_p95(winner):.0f} ms"
    if _recall(best) > _recall(winner):
        points = config["margins"]["recall_at_budget"] * 100
        text += f", the fastest setup within {points:g} points of the best ({best['variant']}, {_recall(best):.1%})"
    text += "."
    paired = score._paired(winner, "recall_at_budget")
    if paired:
        low, high = paired["ci95"]
        text += f" Against {config['baseline']}: {paired['diff'] * 100:+.1f} points [{low * 100:+.1f}, {high * 100:+.1f}]."
    if len(ranked) > 1:
        text += f" Next for the faithfulness check: {ranked[1]['variant']}."
    too_slow = [result["variant"] for result in results if result not in ranked]
    if too_slow:
        text += f" Over the {limit:g} s budget: {', '.join(too_slow)}."
    return text


def summary(folders: Sequence[Path], results: list[dict], config: dict) -> str:
    """The table for the report, the decision, and any warning once."""
    lines = [table.render_table([Path(folder) / runs.METRICS for folder in folders], judge_ok=False), "", verdict(results, config)]
    lines += [f"Warning: {warning}" for warning in dict.fromkeys(w for result in results for w in result["warnings"])]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- the real models
def index_maker(pieces_dir: Path = PIECES_DIR) -> Callable[[Setup], search.Index]:
    """Gives each setup its index, loading each model and each index once. The models stay on the CPU, because
    that is what the latency budget is for, and a laptop with a GPU would otherwise use it without saying."""
    embedders = functools.cache(lambda name: search.Embedder(name, device="cpu"))
    reranker = functools.cache(lambda: search.Reranker(device="cpu"))
    indexes = functools.cache(lambda size, name: search.Index.build(pieces_file(pieces_dir, size), embedders(name)))

    def make(setup: Setup) -> search.Index:
        index = indexes(setup.size, setup.embedder)
        if setup.method == "rerank":
            index.reranker = reranker()
        return index

    return make


def token_counter() -> Callable[[str], int]:
    return chunk.load_tokenizer(chunk.DEFAULT_TOKENIZER)


# --------------------------------------------------------------------- the command
def saved_folders(config: dict, runs_dir: Path) -> list[Path]:
    """Each setup's saved folder for ``--rescore``, in the setups' order. Two for one setup would mean guessing."""
    found: dict[str, list[Path]] = {}
    for folder in sorted(Path(runs_dir).glob(f"*_{EXPERIMENT}_*")):
        if (folder / OUTPUTS).is_file():
            found.setdefault(score.load_run(folder).config.get("variant"), []).append(folder)
    chosen = []
    for setup in setups(config):
        folders = found.get(setup.name, [])
        if not folders:
            raise RetrievalError(f"no saved search for {setup.name} in {Path(runs_dir).as_posix()}; run the command without --rescore")
        if len(folders) > 1:
            names = ", ".join(folder.name for folder in folders)
            raise RetrievalError(f"{len(folders)} folders for {setup.name} ({names}): move the old ones out of {Path(runs_dir).as_posix()}")
        chosen.append(folders[0])
    return chosen


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.retrieval", description="Run and score E4, the search experiment.")
    parser.add_argument("--config", type=Path, default=Path("configs/eval_e4.yaml"), help="the experiment (default: configs/eval_e4.yaml)")
    parser.add_argument("--rescore", action="store_true", help="score the saved searches against the key as it stands; nothing is searched")
    parser.add_argument("--runs-dir", type=Path, default=runs.RUNS_DIR, help=f"where run folders go (default: {runs.RUNS_DIR.as_posix()})")
    parser.add_argument("--pieces-dir", type=Path, default=PIECES_DIR, help=f"where the chunks files are (default: {PIECES_DIR.as_posix()})")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns 0, or 2 (with one sentence on stderr) when it can't run."""
    args = _parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.rescore:
            folders = saved_folders(config, args.runs_dir)
        else:
            check_pieces(config, args.pieces_dir)
            folders = search_setups(config, make_index=index_maker(args.pieces_dir), count_tokens=token_counter(),
                                    runs_dir=args.runs_dir, pieces_dir=args.pieces_dir)
        results = report(folders, config)
    except (RetrievalError, score.ScoreError, OSError, RuntimeError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    text = summary(folders, results, config)
    print("\n" + text, end="")
    (args.runs_dir.parent / SUMMARY).write_text(text, encoding="utf-8", newline="\n")
    print(f"\nWrote {(args.runs_dir.parent / SUMMARY).as_posix()} and one metrics.json per setup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
