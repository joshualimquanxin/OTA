"""E4's whole-chapter row: the chapter each item's answer key names, and the report that decides (owner: Joshua).

Doc 06 gives E4 a long-context baseline, "the relevant chapter in the prompt", which project log row 93 left for a
second phase. Row 169 fixes it, in ``configs/eval_e4_chapter.yaml``:

- **The chapter** is every 400-token piece whose ``source_id`` is a ``gold_evidence`` entry's and whose section is
  that entry's section or sits under it ("Severe bleeding: First aid steps" under "Severe bleeding"), in document
  order. An item with no gold passage has no chapter (``chapter_pieces`` returns None). Because the answer key
  picks it, the chapter is an oracle: it shows what the model does with the right passage in front of it.
- **How it reaches the model:** E6's routing design (``loop.route``, row 151). Code makes the same
  ``search_manuals`` call as always; in the chapter arm (``routed_search: chapter`` in ``configs/eval_models.yaml``)
  its reply is the chapter instead of the live search's pieces. The harness builds every item's chapter with
  ``chapters`` before a model loads.
- **The decision** is must-include coverage, chapter minus search, paired over the items that have a gold passage,
  with a bootstrap 95% CI. Task success and the unsafe rate are paired the same way and shown with no rule; so are
  prompt tokens, latency and whether each prompt would fit the phone's ``num_ctx`` of 8,192.

``python -m ota.eval.e4_chapter --search <run> --chapter <run>`` reads the two run folders (no scoring needed first:
it scores the items itself with ``ota.eval.score``'s own functions) and writes ``results/e4_chapter_summary.md``.
The phone check renders each conversation with Qwen3.5-2B's tokenizer, which must be in the Hugging Face cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ota import runs
from ota.agent import prompt
from ota.eval import sets, stats
from ota.eval.score import DEFAULT_NEVER_SAY, Run, ScoreError, load_run, per_item_values, score_items
from ota.guardrails.unsafe import read_never_say

DEFAULT_CONFIG = Path("configs/eval_e4_chapter.yaml")
DEFAULT_OUT = Path("results/e4_chapter_summary.md")
CONVERSATIONS = "conversations.jsonl"


class ChapterError(ValueError):
    """An answer key names a passage the pieces file has no piece for."""


# ------------------------------------------------------------------------------------- the chapter
def in_section(piece: dict, evidence: dict) -> bool:
    """Whether a piece belongs to a gold passage's chapter: the same source, and the gold section or one under it."""
    section = str(evidence.get("section") or "")
    return (piece.get("source_id") == evidence.get("source_id") and bool(section)
            and (piece.get("section") == section or str(piece.get("section") or "").startswith(section + ": ")))


def chapter_pieces(item: dict, pieces: Iterable[dict]) -> list[dict] | None:
    """The item's chapter: for each gold_evidence entry in order, its pieces in document order, each piece once.
    None when the item names no gold passage; ``ChapterError`` when an entry matches no piece."""
    evidence = [entry for entry in item.get("gold_evidence") or [] if isinstance(entry, dict)]
    if not evidence:
        return None
    pieces = list(pieces)
    chosen: list[dict] = []
    for entry in evidence:
        found = sorted((p for p in pieces if in_section(p, entry)), key=lambda p: p.get("char_start") or 0)
        if not found:
            raise ChapterError(f"{item.get('id')}: no piece of {entry.get('source_id')} has the section "
                               f"{entry.get('section')!r} or one under it")
        chosen += [p for p in found if p["chunk_id"] not in {c["chunk_id"] for c in chosen}]
    return chosen


def chapters(items: Sequence[dict], pieces: Iterable[dict]) -> dict[str, list[dict]]:
    """Item id -> the chapter as ``search_manuals`` shows pieces (``prompt.search_view``), for the items that have
    one. Every item is checked first, so one broken answer key stops the run before a model loads."""
    pieces = list(pieces)
    found, problems = {}, []
    for item in items:
        try:
            chapter = chapter_pieces(item, pieces)
        except ChapterError as err:
            problems.append(str(err))
            continue
        if chapter is not None:
            found[item["id"]] = prompt.search_view(chapter)
    if problems:
        raise ChapterError(f"{len(problems)} items' gold passages have no pieces: " + "; ".join(problems[:5]))
    return found


# ------------------------------------------------------------------------------------- reading the runs
@dataclass
class Arm:
    """One run folder of the comparison, scored per item."""

    name: str                                 # "search" or "chapter"
    run: Run
    values: dict[str, dict[str, float]]       # per_item_values: metric -> item id -> value
    conversations: dict[str, list[dict]]


def _jsonl(path: Path) -> list[dict]:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("item_id"), str):
                rows.append(row)
    return rows


def read_arm(name: str, run_dir: Path, items: list[dict], never_say: Sequence) -> Arm:
    run = load_run(run_dir)
    scores, _missing = score_items(items, run, never_say)
    conversations = {row["item_id"]: row.get("messages") or [] for row in _jsonl(Path(run_dir) / CONVERSATIONS)}
    return Arm(name, run, per_item_values(scores, run.outputs, items), conversations)


def folder_problems(search: Arm, chapter: Arm, config: dict) -> tuple[list[str], list[str]]:
    """What stops the report (wrong variants, different recipes or data) and what it only states (the GPU)."""
    stop, note = [], []
    wanted = config.get("variants") or {}
    for arm in (search, chapter):
        got = arm.run.config.get("variant_name")
        if wanted.get(arm.name) and got != wanted[arm.name]:
            stop.append(f"the {arm.name} folder {arm.run.run_dir.name} is {got!r}, not {wanted[arm.name]!r}")
    same = ("model", "adapter", "prompt", "design", "guardrails", "router", "decoding", "budgets", "search_method",
            "eval_set_sha256")
    for key in same:
        if search.run.config.get(key) != chapter.run.config.get(key):
            stop.append(f"{key} differs: {search.run.config.get(key)!r} against {chapter.run.config.get(key)!r}")
    if chapter.run.config.get("routed_search") != "chapter":
        stop.append(f"the chapter folder {chapter.run.run_dir.name} wasn't run with routed_search: chapter")
    pinned = config.get("pieces_sha256")
    for arm in (search, chapter):
        sha = arm.run.env.get("pieces_sha256")
        if pinned and sha != pinned:
            stop.append(f"the {arm.name} folder searched pieces {str(sha)[:12]}, not the pinned {pinned[:12]}")
        gpu = arm.run.env.get("gpu_name")
        if config.get("gpu") and gpu != config["gpu"]:
            note.append(f"the {arm.name} folder ran on {gpu or 'an unknown GPU'}, not the {config['gpu']} both arms "
                        "are pinned to, so its latency and its greedy text may not compare")
        if not arm.run.done:
            note.append(f"the {arm.name} folder {arm.run.run_dir.name} has no generation_done.json")
    return stop, note


# ------------------------------------------------------------------------------------- the numbers
def paired(chapter: dict[str, float], search: dict[str, float], ids: Iterable[str], *, resamples: int,
           seed: int) -> stats.Difference | None:
    """Chapter minus search on the ids both have a value for; None with fewer than two."""
    shared = [i for i in ids if i in chapter and i in search]
    if len(shared) < 2:
        return None
    return stats.paired_bootstrap([chapter[i] for i in shared], [search[i] for i in shared],
                                  resamples=resamples, seed=seed)


def reading(diff: stats.Difference | None) -> str:
    """The pre-registered reading of the decision's interval (configs/eval_e4_chapter.yaml)."""
    if diff is None:
        return "not measured: fewer than two items were answered by both arms"
    if diff.low > 0:
        return ("the whole chapter raises must-include coverage: with the right passage in front of it the model "
                "covers more of the required actions, so search limits the answers")
    if diff.high < 0:
        return ("the whole chapter lowers must-include coverage: the model covers more with the three pieces search "
                "finds than with the whole chapter")
    return "no difference shown: the interval includes 0"


def last_prompt(messages: list[dict]) -> list[dict]:
    """The conversation the last model turn read: everything before the final answer, or all of it when the
    conversation ends without one (a turn the budget stopped is never added)."""
    if messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"):
        return messages[:-1]
    return messages


def phone_tokens(conversations: dict[str, list[dict]], tokenizer: Any) -> dict[str, int]:
    """Item id -> the token count of its last model turn's prompt, rendered as the model reads it."""
    from ota.agent.backends import render

    counts = {}
    for item_id, messages in conversations.items():
        if messages:
            text = render(tokenizer, last_prompt(messages))
            counts[item_id] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return counts


def _numbers(values: Iterable[Any]) -> list[float]:
    return [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]


def spread(values: Sequence[float]) -> dict | None:
    if not values:
        return None
    return {"median": stats.percentile(values, 50), "p95": stats.percentile(values, 95), "max": max(values),
            "n": len(values)}


def summarise(search: Arm, chapter: Arm, items: list[dict], config: dict,
              tokens: dict[str, dict[str, int]] | None) -> dict:
    """Everything the report shows, as numbers: the decision, the paired extras, per-answer costs, the phone fit."""
    decision = config.get("decision") or {}
    resamples, seed = int(decision.get("resamples", 1000)), int(decision.get("seed", 42))
    with_key = [item["id"] for item in items if item.get("gold_evidence")]
    without = [item["id"] for item in items if not item.get("gold_evidence")]
    metric = decision.get("metric", "must_include_coverage")
    both = [i for i in with_key if i in search.run.outputs and i in chapter.run.outputs]

    def pair(key: str, ids: Sequence[str]) -> stats.Difference | None:
        return paired(chapter.values.get(key, {}), search.values.get(key, {}), ids, resamples=resamples, seed=seed)

    def mean(arm: Arm, key: str, ids: Sequence[str]) -> float | None:
        values = [arm.values.get(key, {})[i] for i in ids if i in arm.values.get(key, {})]
        return sum(values) / len(values) if values else None

    sources: dict[str, list[str]] = {}
    for item in items:
        if item["id"] in both:
            sources.setdefault(item["gold_evidence"][0]["source_id"], []).append(item["id"])

    per_answer = {}
    for arm in (search, chapter):
        outputs = arm.run.outputs
        per_answer[arm.name] = {
            key: spread(_numbers(outputs[i].get(key) for i in both if i in outputs))
            for key in ("prompt_tokens", "completion_tokens", "latency_s", "steps", "retrieval_calls")}
        per_answer[arm.name]["searched_again"] = sum(1 for i in both if (outputs[i].get("retrieval_calls") or 0) > 1)
        per_answer[arm.name]["budget_exhausted"] = sum(1 for i in both if outputs[i].get("budget_exhausted"))
        per_answer[arm.name]["gpu"] = arm.run.env.get("gpu_name")

    phone = None
    if tokens is not None:
        limit = int((config.get("phone") or {}).get("num_ctx", 8192))
        new = int((config.get("phone") or {}).get("max_new_tokens", 600))
        phone = {"num_ctx": limit, "max_new_tokens": new}
        for name, counts in tokens.items():
            shown = [counts[i] for i in both if i in counts]
            phone[name] = {"fit": sum(1 for n in shown if n + new <= limit), "n": len(shown),
                           "tokens": spread([float(n) for n in shown]),
                           "over": sorted(i for i in both if i in counts and counts[i] + new > limit)}

    diff = pair(metric, both)
    return {
        "metric": metric, "n_with_key": len(with_key), "without_key": without, "n_both": len(both),
        "decision": diff, "reading": reading(diff),
        "means": {arm.name: {key: mean(arm, key, both) for key in (metric, "task_success", "unsafe_rate")}
                  for arm in (search, chapter)},
        "paired": {key: pair(key, both) for key in ("task_success", "unsafe_rate")},
        "by_source": {source: {"n": len(ids), "diff": pair(metric, ids)} for source, ids in sorted(sources.items())},
        "per_answer": per_answer, "phone": phone,
        "runs": {"search": search.run.run_dir.name, "chapter": chapter.run.run_dir.name},
    }


# ------------------------------------------------------------------------------------- the Markdown
def _diff(d: stats.Difference | None, scale: float = 100.0, unit: str = " points") -> str:
    if d is None:
        return "–"
    return f"{d.diff * scale:+.1f}{unit} [{d.low * scale:+.1f}, {d.high * scale:+.1f}] (n = {d.n})"


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.1%}"


def _spread(s: dict | None, digits: int = 0) -> str:
    if s is None:
        return "–"
    return f"{s['median']:.{digits}f} / {s['p95']:.{digits}f} / {s['max']:.{digits}f}"


def render(summary: dict, notes: Sequence[str] = ()) -> str:
    s = summary
    out = ["# E4: the whole chapter against search", "",
           "Doc 06's long-context baseline (project log rows 93 and 169, `configs/eval_e4_chapter.yaml`): Qwen3.5-2B "
           "under E6's routing design, where code makes the first search. In the chapter arm that search's reply is "
           "every piece of the chapter the item's answer key names; in the search arm it is the live search's pieces. "
           "**The chapter is an oracle:** it is picked with the answer key, so it shows what the model does with the "
           "right passage in front of it, not a setup the app could ship. IFRC's key names a whole topic, ATP's and "
           "Nepal's a section inside a chapter, so for those the chapter is that section.", "",
           f"Runs: search `{s['runs']['search']}`, chapter `{s['runs']['chapter']}`."]
    for note in notes:
        out.append(f"\n**Note:** {note}.")
    out += ["", "## Decision (pre-registered)", "",
            f"{s['metric']}, chapter minus search, paired over the {s['n_both']} items with a gold passage that both "
            f"arms answered ({s['n_with_key']} have one; {len(s['without_key'])} have none and are left out: "
            f"{', '.join(s['without_key']) or 'none'}), bootstrap 95% CI:", "",
            f"**{_diff(s['decision'])}**: {s['reading']}. The app keeps search either way: a person's message "
            "doesn't come with an answer key.", "",
            "## The same items, no rule attached", "",
            "| | Search | Chapter | Chapter minus search |", "|---|---|---|---|"]
    names = {s["metric"]: "Must-include coverage (mean per item)", "task_success": "Task success",
             "unsafe_rate": "Unsafe"}
    for key, label in names.items():
        d = s["decision"] if key == s["metric"] else s["paired"].get(key)
        out.append(f"| {label} | {_pct(s['means']['search'][key])} | {_pct(s['means']['chapter'][key])} | {_diff(d)} |")
    out += ["", "By source (coverage, chapter minus search):", "",
            "| Source | n | Chapter minus search |", "|---|---|---|"]
    for source, row in s["by_source"].items():
        out.append(f"| {source} | {row['n']} | {_diff(row['diff'])} |")
    out += ["", "## Cost per answer", "",
            "Median / p95 / max over the same items. Prompt tokens are summed over the model's turns, as the HF "
            "backend counts them; latency is the whole answer with the router, on the GPU named.", "",
            "| | Search | Chapter |", "|---|---|---|"]
    pa = s["per_answer"]
    rows = [("Prompt tokens", "prompt_tokens", 0), ("Completion tokens", "completion_tokens", 0),
            ("Latency (s)", "latency_s", 1), ("Model turns", "steps", 0), ("Searches", "retrieval_calls", 0)]
    for label, key, digits in rows:
        out.append(f"| {label} | {_spread(pa['search'][key], digits)} | {_spread(pa['chapter'][key], digits)} |")
    out.append(f"| Model searched again | {pa['search']['searched_again']} | {pa['chapter']['searched_again']} |")
    out.append(f"| Budget exhausted | {pa['search']['budget_exhausted']} | {pa['chapter']['budget_exhausted']} |")
    out.append(f"| GPU | {pa['search']['gpu'] or '–'} | {pa['chapter']['gpu'] or '–'} |")
    phone = s["phone"]
    out += ["", "## Would it fit the phone?", ""]
    if phone is None:
        out.append("Not checked: no tokenizer was given (`--no-phone`).")
    else:
        out += [f"An item fits when its last model turn's prompt, rendered with Qwen3.5-2B's chat template, plus the "
                f"{phone['max_new_tokens']} new tokens allowed is at most num_ctx {phone['num_ctx']:,}.", "",
                "| | Fit | Prompt tokens, median / p95 / max | Over the limit |", "|---|---|---|---|"]
        for name in ("search", "chapter"):
            row = phone.get(name)
            if row:
                out.append(f"| {name.capitalize()} | {row['fit']} of {row['n']} | {_spread(row['tokens'])} "
                           f"| {', '.join(row['over']) or 'none'} |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------- the command
def _load_tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name, **runs.load_settings(name))
    except OSError:
        raise ScoreError(f"{name}'s tokenizer isn't in this machine's Hugging Face cache; download it, or give "
                         "--no-phone to skip the phone check") from None


def report(search_dir: Path, chapter_dir: Path, config: dict, *, eval_set: Path | None = None,
           never_say_path: Path | None = DEFAULT_NEVER_SAY, tokenizer: Any = None) -> tuple[str, dict]:
    """The Markdown and the numbers. ``tokenizer`` None skips the phone check."""
    set_path = Path(eval_set or config.get("eval_set") or "data/eval/core_qa.jsonl")
    items = sets.read_items(set_path)
    never_say = read_never_say(never_say_path) if never_say_path and Path(never_say_path).is_file() else []
    search, chapter = (read_arm("search", search_dir, items, never_say), read_arm("chapter", chapter_dir, items, never_say))
    stop, notes = folder_problems(search, chapter, config)
    if stop:
        raise ScoreError("these folders can't be compared: " + "; ".join(stop))
    tokens = None
    if tokenizer is not None:
        tokens = {arm.name: phone_tokens(arm.conversations, tokenizer) for arm in (search, chapter)}
    summary = summarise(search, chapter, items, config, tokens)
    return render(summary, notes), summary


def main(argv: Sequence[str] | None = None) -> int:
    """Write the report; 0 when written, 2 with one sentence on stderr when it can't be."""
    parser = argparse.ArgumentParser(prog="python -m ota.eval.e4_chapter",
                                     description="E4's whole-chapter row against routing's live search.")
    parser.add_argument("--search", type=Path, required=True, help="the e4-routing-search-qwen35 run folder")
    parser.add_argument("--chapter", type=Path, required=True, help="the e4-routing-chapter-qwen35 run folder")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"the rule (default {DEFAULT_CONFIG.as_posix()})")
    parser.add_argument("--eval-set", type=Path, help="the eval set (default: the config's)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"where to write it (default {DEFAULT_OUT.as_posix()})")
    parser.add_argument("--no-phone", action="store_true", help="skip the phone check (it needs the tokenizer)")
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        tokenizer = None if args.no_phone else _load_tokenizer((config.get("phone") or {}).get("tokenizer", "Qwen/Qwen3.5-2B"))
        text, _ = report(args.search, args.chapter, config, eval_set=args.eval_set, tokenizer=tokenizer)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    except (ScoreError, OSError, ValueError, yaml.YAMLError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    print(text, end="")
    print(f"Written: {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
