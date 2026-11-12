"""S7: why search misses on ``core_qa`` (owner: Search; docs/HANDOVER.md section 5).

``python -m ota.eval.miss_report --run results/runs/20261103_e1_f0ad1a`` writes
``results/search_misses.csv``, one row per item the scorer recorded as **retrieval miss** or
**noisy retrieval** (39 + 12 = 51 on the shipped model's ``core_qa`` run). Each row keeps what the
reading needs:

- the item's message, hazard, country and gold triage;
- every ``search_manuals`` call from ``traces.jsonl``: the query, ``k``, ``country``, and the chunk
  ids and sections that came back;
- the gold passage(s) from ``gold_evidence`` and the piece ids that overlap them;
- whether a gold piece was retrieved (``checks.retrieval_hit``) and cited (``checks.gold_cited``);
- the model's answer steps and citations, and the must-include coverage.

``cause`` and ``note`` are left empty for the hand reading. ``--summarize`` reads a filled CSV and
prints the count per cause, so the write-up's numbers come from the same file.

The causes are fixed before the reading in ``results/search_misses.md`` (project log row 179).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from ota.eval import checks, score, sets
from ota.retrieval.search import read_pieces

RUN = Path("results/runs/20261103_e1_f0ad1a")
EVAL_SET = Path("data/eval/core_qa.jsonl")
PIECES = Path("data/processed/chunks_400.jsonl")
OUT = Path("results/search_misses.csv")
MISS_CAUSES = ("retrieval miss", "noisy retrieval")
CAUSES = ("no-search", "wrong-hazard", "wrong-part", "country-filter", "split-or-heading",
          "right-piece-found-but-unused", "key-questionable", "other")
UNLABELLED = "(unlabelled)"
CHUNK_ID = re.compile(r"[a-z0-9_-]+_s\d+_c\d+")
COLUMNS = (
    "item_id", "failure_cause", "hazard", "country", "gold_triage", "message", "coverage",
    "gold_sections", "gold_chunk_ids", "searches", "returned_sections", "gold_retrieved",
    "gold_cited", "answer_citations", "answer_steps", "cause", "note",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _yes_no(value: bool | None) -> str:
    return "" if value is None else ("yes" if value else "no")


def returned_ids(result: str) -> list[str]:
    """The chunk ids in a trace line's search result, e.g. ``"3 pieces: a_s1_c01, b_s2_c02"``."""
    return CHUNK_ID.findall(result or "")


def search_calls(trace: list[dict]) -> list[dict]:
    """The ``search_manuals`` lines of one item's trace, in order."""
    return [line for line in trace if line.get("tool") == "search_manuals"]


def searches_for(trace: list[dict], pieces_by_id: dict[str, dict]) -> list[dict]:
    """Each search call as the reading needs it: the arguments and what came back."""
    searches = []
    for line in search_calls(trace):
        arguments = line.get("args") if isinstance(line.get("args"), dict) else {}
        ids = returned_ids(str(line.get("result") or ""))
        searches.append({
            "step": line.get("step"),
            "query": arguments.get("query"),
            "k": arguments.get("k"),
            "country": arguments.get("country"),
            "ok": line.get("ok"),
            "returned_ids": ids,
            "returned_sections": [pieces_by_id[chunk_id].get("section")
                                  for chunk_id in ids if chunk_id in pieces_by_id],
        })
    return searches


def gold_chunk_ids(gold_evidence: list[dict], pieces: list[dict]) -> list[str]:
    """The pieces in the cut that overlap a gold passage of the same source."""
    return [piece["chunk_id"] for piece in pieces
            if any(checks.overlaps(piece, span) for span in gold_evidence)]


def row_for(item: dict, output: dict, trace: list[dict], pieces: list[dict],
            pieces_by_id: dict[str, dict]) -> dict:
    """One CSV row for one miss, with the derived flags and empty cause/note."""
    scores = checks.score_item(item, output, trace)
    answer = output.get("answer") if isinstance(output.get("answer"), dict) else {}
    searches = searches_for(trace, pieces_by_id)
    returned_sections: list[str] = []
    for search in searches:
        for section in search["returned_sections"]:
            if section and section not in returned_sections:
                returned_sections.append(section)
    gold = item.get("gold_evidence") or []
    return {
        "item_id": item["id"],
        "failure_cause": output.get("failure_cause") or "",
        "hazard": item.get("hazard") or "",
        "country": item.get("country") or (item.get("trip_profile") or {}).get("country") or "",
        "gold_triage": item.get("gold_triage") or "",
        "message": item.get("user_message") or "",
        "coverage": "" if scores.coverage is None else f"{scores.coverage:.3f}",
        "gold_sections": _json(gold),
        "gold_chunk_ids": _json(gold_chunk_ids(gold, pieces)),
        "searches": _json(searches),
        "returned_sections": _json(returned_sections),
        "gold_retrieved": _yes_no(scores.retrieval_hit),
        "gold_cited": _yes_no(scores.gold_cited),
        "answer_citations": _json(answer.get("citations") or []),
        "answer_steps": _json(answer.get("steps") or []),
        "cause": "",
        "note": "",
    }


def misses(run: score.Run, items: list[dict]) -> list[dict]:
    """The rows for the items the scorer marked as a retrieval miss or a noisy retrieval."""
    rows = []
    for item in items:
        output = run.outputs.get(item["id"])
        if output is None or output.get("task_success") is True:
            continue
        if output.get("failure_cause") not in MISS_CAUSES:
            continue
        rows.append((item, output))
    return rows


def existing_labels(path: Path) -> dict[str, tuple[str, str]]:
    """The ``cause`` and ``note`` already in a CSV, by item id, so a re-run doesn't wipe the reading."""
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return {row["item_id"]: (row.get("cause") or "", row.get("note") or "")
                    for row in csv.DictReader(handle) if row.get("item_id")}
    except (OSError, KeyError):
        return {}


def write_csv(rows: list[dict], path: Path) -> None:
    labels = existing_labels(path)
    for row in rows:
        cause, note = labels.get(row["item_id"], ("", ""))
        row["cause"] = row["cause"] or cause
        row["note"] = row["note"] or note
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(path: Path) -> int:
    """Print the count per cause from a filled CSV, plus the unlabelled rows."""
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as err:
        print(f"error: {path} can't be read ({err.strerror or err})", file=sys.stderr)
        return 2
    counts = Counter((row.get("cause") or "").strip() or UNLABELLED for row in rows)
    for cause in (*CAUSES, UNLABELLED):
        if counts[cause]:
            print(f"{counts[cause]:3d}  {cause}")
    print(f"{len(rows):3d}  rows")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.miss_report",
                                     description="List the core_qa retrieval misses and noisy retrievals for S7.")
    parser.add_argument("--run", type=Path, default=RUN, help="the scored run folder")
    parser.add_argument("--eval-set", type=Path, default=None,
                        help="the eval set (default: the run config's eval_set_path)")
    parser.add_argument("--pieces", type=Path, default=PIECES, help="the pieces file the run searched")
    parser.add_argument("--out", type=Path, default=OUT, help="where to write the CSV")
    parser.add_argument("--summarize", type=Path, default=None,
                        help="instead of writing, print the count per cause from a filled CSV")
    args = parser.parse_args(argv)
    if args.summarize is not None:
        return summarize(args.summarize)

    try:
        run = score.load_run(args.run)
    except score.ScoreError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    eval_set = args.eval_set or (Path(run.config["eval_set_path"]) if run.config.get("eval_set_path") else EVAL_SET)
    try:
        items = sets.read_items(eval_set)
    except sets.SetError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    try:
        pieces = read_pieces(args.pieces)
    except OSError as err:
        print(f"error: {args.pieces} can't be read ({err.strerror or err})", file=sys.stderr)
        return 2

    pieces_by_id = {piece["chunk_id"]: piece for piece in pieces}
    rows = [row_for(item, output, run.traces.get(item["id"], []), pieces, pieces_by_id)
            for item, output in misses(run, items)]
    write_csv(rows, args.out)
    counts = Counter(row["failure_cause"] for row in rows)
    retrieved = sum(1 for row in rows if row["gold_retrieved"] == "yes")
    print(f"{len(rows)} misses: " + ", ".join(f"{cause} {counts[cause]}" for cause in MISS_CAUSES))
    print(f"a gold piece was retrieved on {retrieved} of {len(rows)}; written to {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
