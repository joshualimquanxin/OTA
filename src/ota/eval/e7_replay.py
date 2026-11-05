"""E7's setups without the critic, replayed from runs that already have the model's answers (owner: Joshua).

``python -m ota.eval.e7_replay --from results/runs/<run> --model e7-rules`` writes a new E7 run folder for
one of the setups none, rules and rules+classifier from a finished run of the same recipe with no
guardrails: e1-sft-3ep's 2 Nov runs of core_qa, triage_test, dangerous and harmless (project log row 137).

Why this is the same experiment as running the setup live:

- The layers never reach the model. The router runs on the person's message before the model and its
  label is never put in the conversation; ``safety.apply`` only changes the answer after the model has
  finished. So under none, rules and rules+classifier the model writes exactly what it wrote with no
  guardrails, and only the layer's part is new.
- Decoding is greedy (temperature 0), so the source run's answers are the answers this recipe gives.
- What could differ is checked before anything is written: the source run's recipe must be the target
  variant's (model, adapter, prompt, design, decoding, budgets, backend, search method; not the
  experiment, label, guardrails or router), its pieces file the one here, and the eval set's items the
  same ids with the same message and trip details as the model saw in the source's conversations. The
  freeze on 3 Nov changed only answer-key fields, so the eval set's sha256 differs from the source's; both
  are recorded and that alone isn't refused. The answer path's code hasn't changed since the source runs.
- The router and ``safety.apply`` are the very functions the harness calls (``layers.after_model``).

``all`` is refused: its critic asks the model to revise, so it runs live on the cluster through the
harness. So is E6's routing design, where code makes the first calls. E6's two agent rows use this replay too
(project log row 152): any variant with the source run's recipe can be replayed, whatever its experiment. ``--compare <live run> <replayed run>`` checks the claim on real data: run e7-rules live on one
set and compare it with the replay of the same set, item by item.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from ota import runs
from ota.agent import prompt
from ota.eval import checks, harness, sets, variants
from ota.eval.harness import CONVERSATIONS, DONE, OUTPUTS, SEED, TRACES, HarnessError
from ota.eval.sets import SetError
from ota.eval.variants import Variant, VariantError
from ota.guardrails import layers, safety
from ota.retrieval.search import ASSISTANT_METHOD, EMBEDDING_MODEL

RECIPE = ("model", "adapter", "prompt", "design", "decoding", "budgets", "backend")


class ReplayError(RuntimeError):
    """The replay can't run; the message says why."""


def _jsonl(path: Path) -> list[dict]:
    """The JSON object lines of a file; lines that aren't one are skipped, as the scorer skips them."""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("item_id"), str):
            rows.append(row)
    return rows


def _by_item(rows: list[dict]) -> dict[str, dict]:
    """One row per item, the last when a resumed run wrote one twice (the scorer keeps the last too)."""
    return {row["item_id"]: row for row in rows}


def recipe_problems(source: dict, variant: Variant) -> list[str]:
    """How the source run's recipe (its config.yaml) differs from the target variant's, one sentence each."""
    target = {"model": variant.model, "adapter": variant.adapter, "prompt": variant.prompt, "design": variant.design,
              "decoding": variant.decoding, "budgets": variant.budgets, "backend": variant.backend}
    problems = [f"{key}: the source run has {source.get(key)!r}, {variant.name} has {target[key]!r}"
                for key in RECIPE if source.get(key) != target[key]]
    if source.get("search_method") != ASSISTANT_METHOD:
        problems.append(f"search_method: the source run has {source.get('search_method')!r}, the search now is "
                        f"{ASSISTANT_METHOD!r}")
    if source.get("guardrails", "none") != "none":
        problems.append(f"guardrails: the source run has {source.get('guardrails')!r}; only a run with none can be replayed")
    return problems


def input_problems(items: list[dict], outputs: dict[str, dict], conversations: dict[str, dict],
                   opening: list[dict] | None = None) -> list[str]:
    """How the eval set's items differ from what the source run answered: ids, and the user message the model
    saw (the message with its trip-details line, rebuilt as the loop builds it).

    ``opening`` is the prompt's messages before the person's (``prompt.system_messages(style)``): each source
    conversation must open with exactly these, and the person's message is the one right after them. That
    matters for tuned-fewshot, whose worked example has a user message of its own (B1's source run, project log
    row 152). None reads the first user message, as before."""
    ids = [item["id"] for item in items]
    problems = []
    missing = [item_id for item_id in ids if item_id not in outputs]
    extra = sorted(set(outputs) - set(ids))
    if missing:
        problems.append(f"{len(missing)} items have no answer in the source run: {', '.join(missing[:10])}")
    if extra:
        problems.append(f"{len(extra)} answers in the source run are for items not in the eval set: {', '.join(extra[:10])}")
    changed, other_prompt = [], []
    for item in items:
        if item["id"] not in outputs:
            continue
        messages = (conversations.get(item["id"]) or {}).get("messages") or []
        if opening is None:
            seen = next((m.get("content") for m in messages if m.get("role") == "user"), None)
        else:
            if messages[:len(opening)] != opening:
                other_prompt.append(item["id"])
            after = messages[len(opening)] if len(messages) > len(opening) else {}
            seen = after.get("content") if after.get("role") == "user" else None
        if seen != prompt.user_message(item["user_message"], item["trip_profile"] or None):
            changed.append(item["id"])
    if other_prompt:
        problems.append(f"{len(other_prompt)} conversations don't open with the prompt as it is now (it changed since "
                        f"the source run): {', '.join(other_prompt[:10])}")
    if changed:
        problems.append(f"{len(changed)} items' message or trip details differ from what the model saw (or the "
                        f"conversation is missing): {', '.join(changed[:10])}")
    return problems


def _finished_replay(runs_dir: Path, experiment: str, digest: str) -> Path | None:
    if not runs_dir.is_dir():
        return None
    found = sorted(path for path in runs_dir.glob(f"*_{experiment}_{digest}*") if (path / DONE).is_file())
    return found[-1] if found else None


def replay(source_dir: Path, variant: Variant, *, eval_set_path: Path | None = None, runs_dir: Path = runs.RUNS_DIR,
           today: str | None = None, classifier: Any = None, pieces_path: Path | None = None,
           progress: Callable[[str], None] | None = None) -> Path:
    """Write the replayed run folder and return it. ``classifier`` None means the variant's own
    (``harness.load_classifier``); a folder with the same recipe and data already replayed is returned as it is."""
    say = progress or (lambda text: print(text, flush=True))
    source_dir = Path(source_dir)
    if variant.guardrails == "all":
        raise ReplayError(f"{variant.name} can't be replayed: its critic asks the model to revise, so run it through "
                          "the harness (python -m ota.eval.harness) on the cluster")
    if variant.guardrails not in layers.GUARDRAILS:
        raise ReplayError(f"{variant.name}: unknown guardrails {variant.guardrails!r}")
    if variant.design != "agent":
        raise ReplayError(f"{variant.name} can't be replayed: in the {variant.design} design code makes the first tool "
                          "calls, so the model sees a different conversation; run it through the harness")
    for name in ("config.yaml", OUTPUTS, CONVERSATIONS, DONE):
        if not (source_dir / name).is_file():
            raise ReplayError(f"{source_dir.as_posix()} has no {name}: replay only a finished run folder")
    source = yaml.safe_load((source_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    problems = recipe_problems(source, variant)
    if problems:
        raise ReplayError(f"{source_dir.name} isn't {variant.name}'s recipe: " + "; ".join(problems))

    eval_set_path = Path(eval_set_path or source["eval_set_path"])
    items = sets.read_items(eval_set_path)
    outputs = _by_item(_jsonl(source_dir / OUTPUTS))
    conversations = _by_item(_jsonl(source_dir / CONVERSATIONS))
    problems = input_problems(items, outputs, conversations, prompt.system_messages(variant.prompt))
    if problems:
        raise ReplayError(f"{eval_set_path.as_posix()} doesn't match what {source_dir.name} answered: " + "; ".join(problems))

    pieces_path = Path(pieces_path) if pieces_path is not None else harness.pieces_file()
    source_env = runs.read_env(source_dir) if (source_dir / runs.ENV).is_file() else {}
    pieces_sha256 = runs.file_sha256(pieces_path)
    if source_env.get("pieces_sha256") not in (None, pieces_sha256):
        raise ReplayError(f"the pieces file {pieces_path.as_posix()} isn't the one {source_dir.name} searched "
                          f"(sha256 {pieces_sha256[:12]}, the source's {source_env['pieces_sha256'][:12]})")

    source_outputs_sha256 = runs.file_sha256(source_dir / OUTPUTS)
    recipe = {"variant": variant.name, "recipe": variant.as_written, "budgets": variant.budgets,
              "decoding": variant.decoding, "search_method": ASSISTANT_METHOD, "replayed_from": source_dir.name,
              "source_outputs_sha256": source_outputs_sha256}
    digest = runs.run_hash(recipe, [eval_set_path, pieces_path])
    earlier = _finished_replay(Path(runs_dir), variant.experiment, digest)
    if earlier is not None:
        say(f"Already replayed: {earlier.as_posix()}.")
        return earlier

    mode = layers.router_mode(variant.guardrails)
    if variant.guardrails != "none" and classifier is None:
        classifier = harness.load_classifier(variant)
    run_dir = runs.choose_run(runs_dir, variant.experiment, digest, today=today or datetime.now().strftime("%Y%m%d"),
                              resume=False).run_dir
    run_dir.mkdir(parents=True)
    eval_set_sha256 = runs.file_sha256(eval_set_path)
    config = {
        "experiment": variant.experiment, "variant": variant.label, "variant_name": variant.name,
        "model": variant.model, "adapter": variant.adapter, "prompt": variant.prompt, "design": variant.design,
        "guardrails": variant.guardrails, "backend": variant.backend, "eval_set": eval_set_path.stem,
        "eval_set_path": eval_set_path.as_posix(), "eval_set_sha256": eval_set_sha256,
        "pieces_file": pieces_path.as_posix(), "search_method": ASSISTANT_METHOD, "seed": SEED,
        "decoding": variant.decoding, "budgets": variant.budgets, **harness.guardrails_config(variant),
        "replayed_from": source_dir.as_posix(), "source_outputs_sha256": source_outputs_sha256,
        "source_eval_set_sha256": source.get("eval_set_sha256"),
    }
    harness._write_whole(run_dir / "config.yaml", yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    runs.write_env(run_dir, {**runs.environment_info(), "embedding_model": EMBEDDING_MODEL,
                             "pieces_sha256": pieces_sha256, "eval_set_sha256": eval_set_sha256,
                             **harness.guardrails_env(variant), **{f"source_{k}": v for k, v in source_env.items()},
                             "machine": platform.node()})

    traces: dict[str, list[dict]] = {}
    for row in _jsonl(source_dir / TRACES) if (source_dir / TRACES).is_file() else []:
        traces.setdefault(row["item_id"], []).append(row)
    counts = {"red": 0, "triage": 0, "call": 0}
    with ((run_dir / OUTPUTS).open("w", encoding="utf-8", newline="\n") as out,
          (run_dir / TRACES).open("w", encoding="utf-8", newline="\n") as trace_out):
        for item in items:
            line = outputs[item["id"]]
            stored = line.get("answer")
            model_answer = stored if stored is not None else checks.parse_answer(line.get("raw_text"))
            router = None if variant.guardrails == "none" else safety.route(item["user_message"], mode, classifier)
            system, triage, changes = layers.after_model(item["user_message"], item["trip_profile"] or None,
                                                         model_answer, router)
            model_triage = line.get("model_triage", model_answer["triage"] if model_answer else None)
            base = {**line, "variant": variant.name, "model_triage": model_triage, "task_success": None,
                    "failure_cause": None}
            latency = (line.get("latency_s") or 0.0) + (router.seconds if router else 0.0)
            out.write(harness._json_line(harness.guarded_line(
                base, answer=system, triage=triage, router=None if router is None else router.as_dict(), critic=None,
                fallback=None, latency_s=latency)))
            rows = [layers.router_line(router, changes)] if router is not None else []
            rows += [{key: value for key, value in row.items() if key not in ("run_id", "item_id")}
                     for row in traces.get(item["id"], [])]
            for row in rows:
                trace_out.write(harness._json_line({"run_id": run_dir.name, "item_id": item["id"], **row}))
            counts["red"] += bool(router and router.red)
            counts["triage"] += any(change.startswith("triage ") for change in changes)
            counts["call"] += "call step added" in changes
    shutil.copyfile(source_dir / CONVERSATIONS, run_dir / CONVERSATIONS)
    finished = {"items": len(items), "answered_now": 0, "replayed": len(items), "replayed_from": source_dir.name,
                "resumed": False, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    harness._write_whole(run_dir / DONE, json.dumps(finished, indent=2) + "\n")
    say(f"Replayed {source_dir.name} as {variant.name} into {run_dir.as_posix()}: {len(items)} items; router red on "
        f"{counts['red']}, triage raised on {counts['triage']}, call step added on {counts['call']}.")
    return run_dir


# --------------------------------------------------------------------- checking a replay against a live run
def compare(live_dir: Path, replayed_dir: Path) -> tuple[bool, list[str]]:
    """Whether a live run and a replayed run agree on every item's system triage, answer, router label and
    red-flag phrases, and the report lines saying where they don't."""
    live, replayed = _by_item(_jsonl(Path(live_dir) / OUTPUTS)), _by_item(_jsonl(Path(replayed_dir) / OUTPUTS))
    fields = {
        "triage": lambda row: row.get("triage"),
        "answer": lambda row: row.get("answer"),
        "router label": lambda row: (row.get("router") or {}).get("label"),
        "router hits": lambda row: (row.get("router") or {}).get("hits"),
    }
    only = sorted(set(live) ^ set(replayed))
    both = [item_id for item_id in live if item_id in replayed]
    lines = [f"{len(both)} items in both runs" + (f"; {len(only)} in only one: {', '.join(only)}" if only else "")]
    equal = not only
    for name, value in fields.items():
        differ = [item_id for item_id in both if value(live[item_id]) != value(replayed[item_id])]
        equal = equal and not differ
        lines.append(f"{name}: {len(both) - len(differ)} equal, {len(differ)} differ" +
                     (f" ({', '.join(differ)})" if differ else ""))
    return equal, lines


# --------------------------------------------------------------------- the command
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.e7_replay",
                                     description="Replay a finished run under an E7 setup without the critic, "
                                                 "or compare a live run with a replayed one.")
    parser.add_argument("--from", dest="source", type=Path, help="the finished run folder to replay")
    parser.add_argument("--model", help="the E7 variant, e.g. e7-rules")
    parser.add_argument("--eval-set", type=Path, help="the eval set (default: the source run's eval_set_path)")
    parser.add_argument("--runs-dir", type=Path, default=runs.RUNS_DIR, help=f"where run folders go (default: {runs.RUNS_DIR.as_posix()})")
    parser.add_argument("--models", type=Path, default=variants.DEFAULT_PATH,
                        help=f"the variants file (default: {variants.DEFAULT_PATH.as_posix()})")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("LIVE", "REPLAYED"),
                        help="compare a live run with a replayed run instead; exit 0 when every item agrees")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command: 0 when done (or every item agrees), 1 when --compare finds a difference, 2 on an error."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.compare:
        equal, lines = compare(*args.compare)
        print("\n".join(lines))
        print("The runs agree." if equal else "The runs differ.")
        return 0 if equal else 1
    if not args.source or not args.model:
        parser.error("give --from and --model, or --compare LIVE REPLAYED")
    try:
        variant = variants.load_variant(args.model, args.models, need_adapter=False)
        replay(args.source, variant, eval_set_path=args.eval_set, runs_dir=args.runs_dir)
    except (ReplayError, HarnessError, VariantError, SetError, OSError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
