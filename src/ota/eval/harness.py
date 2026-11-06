"""Answering an eval set: one variant, every item, one run folder (owner: Joshua).

``python -m ota.eval.harness --eval-set data/eval/<set>.jsonl --model <variant> --generate-only`` is the
command the cluster console's eval job runs. It loads the variant (``configs/eval_models.yaml``), answers
each item with the assistant loop, and writes ``results/runs/<YYYYMMDD>_<experiment>_<hash>/``:

- ``config.yaml``: the variant's recipe, the eval set and the pieces file, what the scorer reads;
- ``env.txt``: where it ran, the model, the embedding model, and the eval set's and pieces file's sha256;
- ``outputs.jsonl``: one line per item (docs/INTERFACES.md, "Run folder");
- ``traces.jsonl``: the loop's trace lines, each with ``run_id`` and ``item_id``;
- ``conversations.jsonl``: each item's whole conversation, tool results included;
- ``generation_done.json``: written last, once every item is answered.

The three ``.jsonl`` files grow one item at a time and are flushed after each, so when the cluster
pauses the job, running the same command again continues the folder and answers only the items with
no line yet. A line cut off by the pause stays as one bad line, which the scorer skips, and its item
is answered again. A finished run is never continued: the same command then starts a new folder.

The run's ``search_manuals`` searches the same pieces file the citations are looked up in
(``data/processed/chunks_400.jsonl``, else ``data/chunks_400.jsonl``), which is why uploading the file
into ``data/`` through the console is enough on the cluster.

Every check (the variant, the eval set, ``--items``, the pieces file, one warm-up search) runs before
a model loads, since loading one on the cluster takes minutes. Without ``--generate-only`` the run
scores itself at the end (``ota.eval.score``), which is the handy way on the laptop.

A variant with guardrails other than none (E7) answers each item through ``ota.guardrails.layers``: the
router, the loop, for ``all`` the critic, then ``safety.apply``. Its classifier and never-say list load
before the model, and its lines record the system's answer and triage, the model's own triage, ``router``,
``critic`` and ``fallback``; the trace gets the router's line and the critic's. With guardrails none
nothing of this runs, and the folder is what it always was.

A routing variant with ``routed_search: chapter`` (E4's whole-chapter row, project log row 169) gives the code's
search the item's chapter as its reply (``ota.eval.e4_chapter``); every item's chapter is built and checked before
the model loads, and ``config.yaml`` records ``routed_search``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from ota import runs
from ota.agent import loop, prompt
from ota.agent.backends import BackendError, ChatBackend
from ota.eval import e4_chapter, score, sets, variants
from ota.eval.sets import SetError
from ota.eval.variants import Variant, VariantError
from ota.guardrails import critic, layers
from ota.retrieval.search import ASSISTANT_METHOD, EMBEDDING_MODEL, read_pieces
from ota.tools import manuals, registry

PIECES = (Path("data/processed/chunks_400.jsonl"), Path("data/chunks_400.jsonl"))  # the console uploads only into data/
DONE = "generation_done.json"
OUTPUTS, TRACES, CONVERSATIONS = "outputs.jsonl", "traces.jsonl", "conversations.jsonl"
SEED = 42  # recorded in config.yaml; decoding is greedy, so nothing is drawn at random
NEVER_SAY = Path("data/eval/never_say.jsonl")  # the critic's list, the one the scorer reads
ROUTER_FILE = "router.json"  # what a trained classifier folder holds next to its weights


class HarnessError(RuntimeError):
    """The run can't start; the message says what to do."""


def pieces_file(candidates: Sequence[Path] = PIECES) -> Path:
    """The pieces file the run's citations are looked up in: the first of ``candidates`` that exists."""
    for path in candidates:
        if path.is_file():
            return path
    names = " or ".join(path.as_posix() for path in candidates)
    raise HarnessError(f"no pieces file: {names}; on the cluster, console → Files & backup → Upload a file puts it in data/")


def read_done(outputs: Path) -> tuple[set[str], int]:
    """The item ids that have a line in ``outputs.jsonl``, and the number of lines that aren't JSON with an item_id."""
    done: set[str] = set()
    torn = 0
    if not outputs.is_file():
        return done, torn
    # errors="replace": a line cut off in the middle of a character must not stop the run from continuing
    for line in outputs.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            torn += 1
            continue
        if isinstance(row, dict) and isinstance(row.get("item_id"), str):
            done.add(row["item_id"])
        else:
            torn += 1
    return done, torn


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def output_line(item: dict, variant: Variant, result: loop.Result, pieces: dict[str, dict]) -> dict:
    """One item's line in ``outputs.jsonl``. The scorer fills ``task_success`` and ``failure_cause`` later;
    ``router``, ``critic`` and ``fallback`` stay None until E6 and E7 add them."""
    retrieved = []
    for chunk_id in result.retrieved_ids:
        piece = pieces.get(chunk_id, {})
        retrieved.append({"chunk_id": chunk_id, "source_id": piece.get("source_id"),
                          "char_start": piece.get("char_start"), "char_end": piece.get("char_end")})
    return {
        "item_id": item["id"], "variant": variant.name, "triage": result.model_triage,
        "model_triage": result.model_triage, "task_success": None, "failure_cause": None,
        "answer": result.answer, "raw_text": result.text, "retrieved": retrieved,
        "steps": result.steps, "retrieval_calls": result.retrieval_calls, "budget_exhausted": result.budget_exhausted,
        "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
        "latency_s": _rounded(result.latency_s, 3), "ttft_s": _rounded(result.ttft_s, 3),
        "gen_tokens_per_s": _rounded(result.gen_tokens_per_s, 2), "truncated": result.truncated,
        "router": None, "critic": None, "fallback": None,
    }


def guarded_line(line: dict, *, answer: dict | None, triage: str | None, router: dict | None, critic: dict | None,
                 fallback: str | None, latency_s: float) -> dict:
    """An outputs.jsonl line with the guardrail layer's fields: the system's answer and triage (the model's own
    stays in ``model_triage`` and ``raw_text``), ``router``, ``critic``, ``fallback``, and the time with the
    layer's included. Shared by the harness and the replay (``ota.eval.e7_replay``), so both write the same."""
    return {**line, "triage": triage, "answer": answer, "latency_s": _rounded(latency_s, 3),
            "router": router, "critic": critic, "fallback": fallback}


def load_classifier(variant: Variant) -> Any:
    """The variant's triage classifier (one thread, as on the phone), or None when its guardrails don't ask it."""
    if variant.guardrails not in layers.NEEDS_CLASSIFIER:
        return None
    folder = Path(variant.router or "")
    if not (folder / ROUTER_FILE).is_file():
        raise HarnessError(f"the classifier folder {folder.as_posix()} has no {ROUTER_FILE}: on the cluster, console → "
                           "Files & backup → upload the trained router folder, or Get the latest code if it moved")
    from ota.guardrails.classifier import TriageClassifier
    try:
        return TriageClassifier.load(folder, threads=1)
    except (OSError, ValueError) as err:
        raise HarnessError(f"the classifier in {folder.as_posix()} can't load ({err}); upload the trained router "
                           "folder again through console → Files & backup") from None


def load_never_say(variant: Variant, path: Path = NEVER_SAY) -> list[critic.NeverSay]:
    """The critic's never-say list for guardrails all, else an empty list."""
    if variant.guardrails != "all":
        return []
    try:
        return critic.read_never_say(path)
    except OSError:
        raise HarnessError(f"no never-say list at {Path(path).as_posix()}: console → Files & backup → Get the latest "
                           "code") from None
    except ValueError as err:
        raise HarnessError(f"the never-say list is broken: {err}") from None


def _json_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def _write_whole(path: Path, text: str) -> None:
    """Write a whole file under a temporary name first, so a stopped job never leaves half of it."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _end_with_newline(path: Path) -> None:
    """If the job stopped mid-line, end that line, so the next one starts on a line of its own."""
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        last = handle.read(1)
    if last != b"\n":
        with path.open("ab") as handle:
            handle.write(b"\n")


def _pieces_by_id(path: Path) -> dict[str, dict]:
    try:
        return {piece["chunk_id"]: piece for piece in read_pieces(path)}
    except (ValueError, KeyError, TypeError):
        raise HarnessError(f"{path.as_posix()} isn't a pieces file (one JSON piece with a chunk_id per line): "
                           "cut it again with python -m ota.retrieval.chunk") from None


def tools_for(pieces_path: Path) -> Callable[[str, Any], Any]:
    """The tools as the assistant runs them (``registry.run_tool``, arguments checked against the
    tool table), with ``search_manuals`` searching ``pieces_path`` instead of the search's default file,
    through the tool itself, so its relevance gate applies here as in the app."""
    functions = {**registry.FUNCTIONS, "search_manuals": partial(manuals.search_pieces, pieces_path)}
    return lambda name, arguments: registry.run_tool(name, arguments, functions=functions)


def warm_up(tools: Callable[[str, Any], Any], item: dict) -> None:
    """One search before the model loads. It stops the run when search can't work (on a compute node
    without the embedder every item would get an error instead of pieces, and the run would still
    finish), and it loads the embedder and the index, so the first item's timings don't carry them."""
    result = tools("search_manuals", {"query": item["user_message"][:60], "k": 1})
    if isinstance(result, dict) and "error" in result:
        raise HarnessError(f"the first search failed ({result['error']}); if the embedder is missing on this machine: "
                           f"console → Setup actions → Download a Hugging Face model ({EMBEDDING_MODEL})")


def generate(variant: Variant, items: list[dict], backend_factory: Callable[[], ChatBackend], *, eval_set_path: Path,
             runs_dir: Path = runs.RUNS_DIR, resume: bool = True, today: str | None = None,
             pieces_path: Path | None = None, tools: Callable[[str, Any], Any] | None = None,
             progress: Callable[[str], None] | None = None, subset: bool = False,
             classifier: Any = None, never_say: list[critic.NeverSay] | None = None,
             never_say_path: Path = NEVER_SAY) -> Path:
    """Answer every item that has no line yet and return the run folder.

    ``subset`` says ``items`` are fewer than the whole eval set (``--limit``, ``--items``): their ids
    then go into the run's hash, so such a run gets a folder of its own and never continues, or marks
    finished, a full run's folder. ``tools`` None means ``tools_for(pieces_path)``.

    The folder is chosen and one warm-up search runs (``warm_up``) before ``backend_factory`` is
    called, so nothing that can be checked waits for a model to load; both run only when an item is
    left to answer. A new folder is made only once the model has loaded, so a model that fails to
    load leaves nothing behind. For a variant with guardrails, ``classifier`` and ``never_say`` None mean
    the variant's own (``load_classifier``, ``load_never_say``), loaded before the warm-up search. An error while answering an item (a ``BackendError``, a crash) comes
    through; the lines already written stay, so the folder can be continued.
    """
    if not items:
        raise HarnessError(f"{Path(eval_set_path).as_posix()}: there are no items to answer")
    say = progress or partial(print, flush=True)
    eval_set_path = Path(eval_set_path)
    pieces_path = Path(pieces_path) if pieces_path is not None else pieces_file()
    tools = tools if tools is not None else tools_for(pieces_path)
    eval_set_sha256, pieces_sha256 = runs.file_sha256(eval_set_path), runs.file_sha256(pieces_path)
    pieces = _pieces_by_id(pieces_path)
    try:
        search_replies = e4_chapter.chapters(items, pieces.values()) if variant.routed_search == "chapter" else {}
    except e4_chapter.ChapterError as err:
        raise HarnessError(f"{err}; is {pieces_path.as_posix()} the pieces file the answer key was built on?") from None
    settings = loop.Settings(system_messages=prompt.system_messages(variant.prompt),
                             max_steps=variant.budgets["max_steps"],
                             max_retrieval_calls=variant.budgets["max_retrieval_calls"])

    recipe = {"variant": variant.name, "recipe": variant.as_written, "budgets": variant.budgets,
              "decoding": variant.decoding, "search_method": ASSISTANT_METHOD}
    if subset:
        recipe["subset"] = sorted(item["id"] for item in items)
    guarded = variant.guardrails != "none"
    data_files = [eval_set_path, pieces_path] + ([Path(never_say_path)] if variant.guardrails == "all" else [])
    digest = runs.run_hash(recipe, data_files)
    choice = runs.choose_run(runs_dir, variant.experiment, digest, today=today or datetime.now().strftime("%Y%m%d"),
                             resume=resume, in_progress=lambda folder: (folder / OUTPUTS).is_file(),
                             finished=lambda folder: (folder / DONE).is_file() or runs.is_finished(folder))
    run_dir = choice.run_dir
    resumed = (run_dir / OUTPUTS).is_file()
    done, torn = read_done(run_dir / OUTPUTS)
    total = len(items)
    todo = [item for item in items if item["id"] not in done]

    # The warm-up search and the model load come before a new folder is made, so a failure leaves no stub behind.
    backend: ChatBackend | None = None
    if todo:
        if guarded:
            classifier = classifier if classifier is not None else load_classifier(variant)
            never_say = never_say if never_say is not None else load_never_say(variant, never_say_path)
        warm_up(tools, todo[0])
        backend = backend_factory()

    run_dir.mkdir(parents=True, exist_ok=True)
    if resumed:
        runs.add_resume_note(run_dir, f"{socket.gethostname()}: {runs.environment_info().get('gpu_name', 'none')}")
        for name in (OUTPUTS, TRACES, CONVERSATIONS):
            _end_with_newline(run_dir / name)
        note = f"; {torn} torn line{'' if torn == 1 else 's'} in {OUTPUTS} left for the scorer to skip" if torn else ""
        say(f"Continuing {run_dir.as_posix()}: {total - len(todo)} of {total} items were answered before{note}.")
    else:
        config = {
            "experiment": variant.experiment, "variant": variant.label, "variant_name": variant.name,
            "model": variant.model, "adapter": variant.adapter, "prompt": variant.prompt, "design": variant.design,
            "guardrails": variant.guardrails, "backend": variant.backend, "eval_set": eval_set_path.stem,
            "eval_set_path": eval_set_path.as_posix(), "eval_set_sha256": eval_set_sha256,
            "pieces_file": pieces_path.as_posix(), "search_method": ASSISTANT_METHOD, "seed": SEED,
            "decoding": variant.decoding, "budgets": variant.budgets,
        }
        if variant.routed_search != "search":
            config["routed_search"] = variant.routed_search
        config.update(guardrails_config(variant, never_say_path))
        _write_whole(run_dir / "config.yaml", yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        runs.write_env(run_dir, {**runs.environment_info(), **backend.describe(), "embedding_model": EMBEDDING_MODEL,
                                 "pieces_sha256": pieces_sha256, "eval_set_sha256": eval_set_sha256,
                                 **guardrails_env(variant, never_say_path), "machine": platform.node()})
        say(f"Starting {run_dir.as_posix()}: {total} items to answer.")

    answered = 0
    if backend is not None:
        with ((run_dir / OUTPUTS).open("a", encoding="utf-8", newline="\n") as outputs,
              (run_dir / TRACES).open("a", encoding="utf-8", newline="\n") as traces,
              (run_dir / CONVERSATIONS).open("a", encoding="utf-8", newline="\n") as conversations):
            for item in todo:
                if guarded:
                    layered = layers.answer(item["user_message"], item["trip_profile"] or None, backend, settings,
                                            guardrails=variant.guardrails, classifier=classifier,
                                            never_say=never_say or [], tools=tools, design=variant.design,
                                            search_reply=search_replies.get(item["id"]))
                    result, trace, latency_s = layered.result, layered.trace, layered.latency_s
                    line = guarded_line(output_line(item, variant, result, pieces), answer=layered.answer,
                                        triage=layered.triage, router=layered.router, critic=layered.critic,
                                        fallback=layered.fallback, latency_s=layered.latency_s)
                    shown = layered.triage or "no answer"
                    if layered.triage != result.model_triage:
                        shown += f" (model: {result.model_triage or 'no answer'})"
                    if layered.fallback:
                        shown += ", card fallback"
                else:
                    result = loop.answer(item["user_message"], item["trip_profile"] or None, backend, settings, tools=tools)
                    line, trace, latency_s = output_line(item, variant, result, pieces), result.trace, result.latency_s
                    shown = result.model_triage or "no answer"
                outputs.write(_json_line(line))
                for row in trace:
                    traces.write(_json_line({"run_id": run_dir.name, "item_id": item["id"], **row}))
                conversations.write(_json_line({"item_id": item["id"], "messages": result.messages}))
                for handle in (outputs, traces, conversations):
                    handle.flush()
                answered += 1
                warning = ", prompt truncated" if result.truncated else ""
                say(f"{total - len(todo) + answered}/{total} {item['id']}: {shown} in {latency_s:.1f} s{warning}")

    finished = {"items": total, "answered_now": answered, "resumed": resumed,
                "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _write_whole(run_dir / DONE, json.dumps(finished, indent=2) + "\n")
    return run_dir


def guardrails_config(variant: Variant, never_say_path: Path = NEVER_SAY) -> dict:
    """What config.yaml adds for a variant with guardrails: the router folder and, for all, the never-say file."""
    if variant.guardrails == "none":
        return {}
    config: dict[str, Any] = {"router": variant.router}
    if variant.guardrails == "all":
        config.update(never_say_file=Path(never_say_path).as_posix(), never_say_sha256=runs.file_sha256(never_say_path))
    return config


def guardrails_env(variant: Variant, never_say_path: Path = NEVER_SAY) -> dict:
    """What env.txt adds for a variant with guardrails: the setup, the classifier's weights and the never-say file."""
    if variant.guardrails == "none":
        return {}
    env: dict[str, Any] = {"guardrails": variant.guardrails, "router": variant.router or "none"}
    weights = Path(variant.router or "") / "model.safetensors"
    if variant.router and weights.is_file():
        env["router_sha256"] = runs.file_sha256(weights)
    if variant.guardrails == "all":
        env["never_say_sha256"] = runs.file_sha256(never_say_path)
    return env


# --------------------------------------------------------------------- the command
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.harness",
                                     description="Answer an eval set with one variant and write a run folder.")
    parser.add_argument("--eval-set", type=Path, required=True, help="the eval set, e.g. data/eval/core_qa.jsonl")
    parser.add_argument("--model", required=True, help="the variant's name in the variants file, e.g. e1-b0")
    parser.add_argument("--generate-only", action="store_true",
                        help="write the answers only (the cluster job); without it the run is scored at the end")
    parser.add_argument("--limit", type=int, help="answer only the first N items")
    parser.add_argument("--items", help="answer only these item ids, comma-separated, e.g. core-0001,core-0007")
    parser.add_argument("--resume", choices=("auto", "never"), default="auto",
                        help="auto (default): continue an unfinished run with the same recipe and data")
    parser.add_argument("--runs-dir", type=Path, default=runs.RUNS_DIR, help=f"where run folders go (default: {runs.RUNS_DIR.as_posix()})")
    parser.add_argument("--models", type=Path, default=variants.DEFAULT_PATH,
                        help=f"the variants file (default: {variants.DEFAULT_PATH.as_posix()})")
    return parser


def _pick(items: list[dict], wanted: str | None, limit: int | None, set_path: Path) -> tuple[list[dict], bool]:
    """The items ``--items`` and then ``--limit`` leave, in the set's order, and whether they are fewer
    than the whole set (``generate``'s ``subset``)."""
    picked = items
    if wanted is not None:
        ids = list(dict.fromkeys(part.strip() for part in wanted.split(",") if part.strip()))
        known = {item["id"] for item in items}
        missing = [item_id for item_id in ids if item_id not in known]
        if missing:
            raise HarnessError(f"items not in {set_path.as_posix()}: {', '.join(missing)}")
        picked = [item for item in picked if item["id"] in ids]
    if limit is not None:
        picked = picked[:limit]
    return picked, len(picked) < len(items)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns 0, or 2 (with one sentence on stderr) when the run can't start or a model fails."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")
    try:
        variant = variants.load_variant(args.model, args.models)
        items, subset = _pick(sets.read_items(args.eval_set), args.items, args.limit, args.eval_set)
        pieces_path = pieces_file()
        run_dir = generate(variant, items, lambda: variants.make_backend(variant), eval_set_path=args.eval_set,
                           runs_dir=args.runs_dir, resume=args.resume == "auto", pieces_path=pieces_path, subset=subset)
    except (HarnessError, VariantError, SetError, BackendError, OSError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    if args.generate_only:
        return 0
    return score.main(["--run", str(run_dir), "--eval-set", str(args.eval_set)])


if __name__ == "__main__":
    raise SystemExit(main())
