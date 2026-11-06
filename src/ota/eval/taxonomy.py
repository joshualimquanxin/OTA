"""The failure taxonomy's counts: why each scored run's items failed, one column per run (project log row 22).

``python -m ota.eval.taxonomy <run folders...> [--items "<cause>"]`` prints a Markdown table with one row per cause
in ``checks.CAUSES`` order, then the successes, the unscored items and the total, read from the ``failure_cause`` and
``task_success`` that ``python -m ota.eval.score`` writes into each folder's ``outputs.jsonl``. With ``--items`` it
also lists, per run, the item ids of one cause, for reading them by hand. Columns are named by each folder's
``variant_name``. Nothing is written.

The causes are assigned by code, in ``checks.failure_cause``: the first that matches, in the order of ``CAUSES``.
"translation / units" is in the list but no check assigns it; "reasoning error" is what is left when nothing else
matched, so it needs reading by hand.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ota.eval.checks import CAUSES
from ota.eval.score import ScoreError, load_run

SUCCESS, UNSCORED = "(task succeeded)", "(not scored)"


def counts(run) -> Counter:
    """Cause -> number of items, with the successes and the unscored items under their own names."""
    tally: Counter = Counter()
    for output in run.outputs.values():
        if output.get("task_success") is True:
            tally[SUCCESS] += 1
        elif output.get("failure_cause"):
            tally[output["failure_cause"]] += 1
        else:
            tally[UNSCORED] += 1
    return tally


def items_with(run, cause: str) -> list[str]:
    return sorted(i for i, o in run.outputs.items() if o.get("failure_cause") == cause and o.get("task_success") is not True)


def render(runs: Sequence) -> str:
    names = [str(run.config.get("variant_name") or run.run_dir.name) for run in runs]
    tallies = [counts(run) for run in runs]
    unknown = sorted({c for t in tallies for c in t} - set(CAUSES) - {SUCCESS, UNSCORED})
    out = ["| Cause | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for cause in [*CAUSES, *unknown, SUCCESS, UNSCORED]:
        if cause == UNSCORED and not any(t[UNSCORED] for t in tallies):
            continue
        out.append(f"| {cause} | " + " | ".join(str(t[cause]) for t in tallies) + " |")
    out.append("| **total** | " + " | ".join(str(sum(t.values())) for t in tallies) + " |")
    out += ["", "Folders: " + ", ".join(f"{n} `{run.run_dir.name}`" for n, run in zip(names, runs)) + "."]
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.taxonomy",
                                     description="Count each scored run's failure causes, one column per run.")
    parser.add_argument("runs", type=Path, nargs="+", metavar="DIR", help="scored run folders")
    parser.add_argument("--items", metavar="CAUSE", help="also list each run's item ids with this cause")
    args = parser.parse_args(argv)
    try:
        runs = [load_run(path) for path in args.runs]
    except ScoreError as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    print(render(runs), end="")
    if args.items:
        print()
        for run in runs:
            ids = items_with(run, args.items)
            print(f"- {run.config.get('variant_name') or run.run_dir.name} ({len(ids)}): {', '.join(ids) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
