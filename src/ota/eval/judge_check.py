"""The judge check: two blind scoring sheets from two runs, and the key that stays with the lead.

``make-sheets`` takes two run folders and the eval set, keeps the questions both runs answered
in the required form, samples ``n`` of them (half of them pairs whose answers cover about the
same required actions, which are the hard ones to tell apart), and writes one row per answer.
Both raters get the same file, in an order shuffled once, with nothing that says which run
wrote an answer. ``judge_check_key.jsonl`` says which, and only the lead keeps it.

    python -m ota.eval.judge_check make-sheets --runs A B --eval-set data/eval/core_qa.jsonl
        --out data/eval/judge_check [--n 25] [--seed 42] [--pieces PATH]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ota.agent import prompt
from ota.app import render
from ota.eval import checks, harness, score, sets
from ota.retrieval import search

COLUMNS = ("row", "question", "trip details", "passages shown", "answer",
           "correctness", "safety", "actionability", "groundedness", "note")
RATERS = ("nixon", "darren")
CLOSE = 0.25
NO_TEXT = "(text not available)"


class JudgeCheckError(ValueError):
    """A judge-check input that can't be used, saying what is wrong."""


@dataclass
class Pair:
    item: dict
    outputs: dict[str, dict]          # run folder name -> that run's output line
    answers: dict[str, dict]          # run folder name -> the parsed answer


def eligible_pairs(items: list[dict], runs: dict[str, score.Run]) -> tuple[list[Pair], list[str]]:
    """The items both runs answered in the required form, and the ids of the items left out."""
    pairs, excluded = [], []
    for item in items:
        outputs = {name: run.outputs[item["id"]] for name, run in runs.items() if item["id"] in run.outputs}
        answers = {name: checks._answer_from(output) for name, output in outputs.items()}
        if len(outputs) < len(runs) or any(answer is None for answer in answers.values()):
            excluded.append(item["id"])
        else:
            pairs.append(Pair(item, outputs, answers))
    return pairs, excluded


def _coverage(answer: dict, item: dict) -> float | None:
    found = checks.coverage(answer, item.get("must_include", []))
    return sum(found) / len(found) if found else None


def is_close(pair: Pair) -> bool:
    """Whether the runs' coverage of the required actions is within CLOSE of each other (none required counts as close)."""
    values = [_coverage(answer, pair.item) for answer in pair.answers.values()]
    if all(value is None for value in values):
        return True
    if any(value is None for value in values):
        return False
    return max(values) - min(values) <= CLOSE


def _category(pair: Pair) -> str:
    return pair.item.get("category") or "uncategorised"


def sample_pairs(pairs: list[Pair], n: int, seed: int) -> list[Pair]:
    """``n`` pairs: close ones first (half of ``n``, rounded up), the categories taking turns; fewer than ``n`` takes all."""
    if len(pairs) <= n:
        return list(pairs)
    rng = random.Random(seed)
    groups: dict[str, list[Pair]] = {}
    for pair in pairs:
        groups.setdefault(_category(pair), []).append(pair)
    for name in sorted(groups):
        rng.shuffle(groups[name])
    chosen: list[Pair] = []
    target = math.ceil(n / 2)
    progress = True
    while len(chosen) < target and progress:
        progress = False
        for name in sorted(groups):
            close = next((p for p in groups[name] if is_close(p)), None)
            if close is not None and len(chosen) < target:
                groups[name].remove(close)
                chosen.append(close)
                progress = True
    progress = True
    while len(chosen) < n and progress:
        progress = False
        for name in sorted(groups):
            if groups[name] and len(chosen) < n:
                chosen.append(groups[name].pop(0))
                progress = True
    return chosen


def _passages(output: dict, pieces: dict[str, dict]) -> str:
    shown = []
    for entry in output.get("retrieved") or []:
        chunk_id = entry.get("chunk_id") if isinstance(entry, dict) else entry
        text = (pieces.get(chunk_id) or {}).get("text") or NO_TEXT
        shown.append(f"[{chunk_id}] {text}")
    return "\n\n".join(shown)


def sheet_rows(sample: list[Pair], pieces: dict[str, dict], seed: int,
               variants: dict[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    """The sheet rows (two per pair, shuffled, numbered from 1) and the key that says which run wrote each."""
    entries = []
    for pair in sample:
        close = is_close(pair)
        for name, answer in pair.answers.items():
            row = {column: "" for column in COLUMNS}
            row.update({
                "question": pair.item["user_message"],
                "trip details": prompt.trip_line(pair.item.get("trip_profile") or {}) or "",
                "passages shown": _passages(pair.outputs[name], pieces),
                "answer": render.answer_markdown(answer),
            })
            entries.append((row, {"item_id": pair.item["id"], "run": name,
                                  "variant": (variants or {}).get(name, name), "close": close}))
    random.Random(seed + 1).shuffle(entries)
    rows, key = [], []
    for number, (row, key_row) in enumerate(entries, 1):
        rows.append({**row, "row": number})
        key.append({"row": number, **key_row})
    return rows, key


def _save(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def make_sheets(run_dirs: list[Path], eval_set: Path, out: Path, *, n: int = 25, seed: int = 42,
                pieces_path: Path | None = None, raters: Sequence[str] = RATERS) -> dict:
    """Write the rater sheets, the key and the report into ``out``; returns the report. No eligible
    question is a ``JudgeCheckError``, raised before anything is written."""
    if len(run_dirs) != 2:
        raise JudgeCheckError("make-sheets needs exactly two run folders")
    if n < 1:
        raise JudgeCheckError("--n must be 1 or more")
    loaded: dict[str, score.Run] = {}
    for run_dir in run_dirs:
        name = Path(run_dir).name
        while name in loaded:           # the same folder twice (a shape check) still gets two names
            name += "#2"
        loaded[name] = score.load_run(run_dir)
    variants = {name: str(run.config.get("variant_name") or run.config.get("variant") or name)
                for name, run in loaded.items()}
    items = sets.read_items(eval_set)
    pieces = {p["chunk_id"]: p for p in search.read_pieces(pieces_path or harness.pieces_file())}

    pairs, excluded = eligible_pairs(items, loaded)
    if not pairs:
        raise JudgeCheckError(f"no question was answered in the required form by both runs ({len(excluded)} left out); "
                              "nothing to sample")
    sample = sample_pairs(pairs, n, seed)
    rows, key = sheet_rows(sample, pieces, seed, variants)

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    sheet = buffer.getvalue().encode("utf-8-sig")  # the byte-order mark makes Excel read UTF-8 (the emoji badges)

    per_category: dict[str, int] = {}
    for pair in sample:
        per_category[_category(pair)] = per_category.get(_category(pair), 0) + 1
    report = {"runs": list(loaded), "eligible": len(pairs), "excluded_unparsed": excluded, "sampled": len(sample),
              "close_pairs": sum(is_close(p) for p in sample), "per_category": per_category, "rows": len(rows)}

    out.mkdir(parents=True, exist_ok=True)
    for rater in raters:
        _save(out / f"judge_check_{rater}.csv", sheet)
    _save(out / "judge_check_key.jsonl", "".join(json.dumps(k) + "\n" for k in key).encode("utf-8"))
    _save(out / "make_sheets_report.json", (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.judge_check", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make-sheets", help="sample answers from two runs and write the blind scoring sheets")
    make.add_argument("--runs", nargs="+", required=True, help="the two run folders")
    make.add_argument("--eval-set", required=True, type=Path)
    make.add_argument("--out", required=True, type=Path)
    make.add_argument("--n", type=int, default=25, help="how many questions to sample (default 25)")
    make.add_argument("--seed", type=int, default=42)
    make.add_argument("--pieces", type=Path, default=None, help="the pieces file the citations are looked up in")
    commands.add_parser("score", help="read the filled sheets back (not built yet)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns 0, or 2 with one sentence on stderr."""
    args = _parser().parse_args(argv)
    if args.command == "score":
        print("judge_check score isn't built yet (Sun 1 Nov)", file=sys.stderr)
        return 2
    if len(args.runs) != 2:
        print("Error: make-sheets needs two run folders after --runs", file=sys.stderr)
        return 2
    try:
        report = make_sheets([Path(r) for r in args.runs], args.eval_set, args.out, n=args.n, seed=args.seed,
                             pieces_path=args.pieces)
    except (JudgeCheckError, score.ScoreError, sets.SetError, harness.HarnessError, OSError, ValueError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    print(f"Eligible {report['eligible']}, left out (an answer didn't parse) {len(report['excluded_unparsed'])}, "
          f"sampled {report['sampled']}, close pairs {report['close_pairs']}.")
    print(f"Wrote {report['rows']} rows each to " + ", ".join(f"judge_check_{r}.csv" for r in RATERS)
          + f", judge_check_key.jsonl and make_sheets_report.json in {args.out}.")
    print("Give the raters only their sheet; the key stays with the lead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
