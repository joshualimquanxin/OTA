"""E1's summary: does fine-tuning help beyond prompting, and which base ships (owner: Joshua).

``python -m ota.eval.e1_report <run folders...> [--eval-config configs/eval_e1.yaml] [--out results/e1_summary.md]``
reads E1's run folders and writes one Markdown file. Each folder's slot comes from its ``config.yaml``: the
``variant_name`` (``e1-b0``, ``e1-b1``, ``e1-sft-3ep``, ``e1-sft``, ``e1-sft-granite4-1b``, ``e1-sft-qwen35-2b``)
and the ``eval_set`` (``core_qa`` or ``triage_test``). A ``core_qa`` folder must be scored first
(``python -m ota.eval.score --run <dir> --baseline <B1's dir> --eval-config configs/eval_e1.yaml``); a
``triage_test`` folder is only read, never rescored, so its saved ``metrics.json`` stays as it is.

The file holds:

- **Table E1** (doc 06): B0, B1, ``e1-sft-3ep`` and the two-epoch ``e1-sft`` on ``core_qa``, each metric with its
  95% interval from ``metrics.json``. The judge's columns are left out: J failed twice (project log row 148).
- **Against B1:** each row's paired differences from its ``metrics.json`` and the pre-registered verdict
  (``score.verdict``: both ``schema_validity`` and ``tool_call_accuracy`` above 0, ``unsafe_rate`` within its
  margin; rows 148 and 156). ``e1-sft-3ep``'s verdict is E1's answer; ``e1-sft`` is reported, not competing (row 98).
- **The bases** (row 81): ``e1-sft-3ep``, Granite-4.0-1B and Qwen3.5-2B on ``core_qa``, their E1 verdicts, and
  their paired differences against ``e1-sft-3ep`` as context.
- **The base choice:** row 144's tie-break, which row 148 left as the only step. On ``triage_test``, another base
  replaces ``e1-sft-3ep`` only if its paired 95% interval of triage accuracy against ``e1-sft-3ep`` lies entirely
  above 0 (a limit of exactly 0 is not a win, row 105).
- **Run folders used.**

Paired differences not in a ``metrics.json`` (the bases against ``e1-sft-3ep``, the tie-break) are recomputed in
memory with the scorer's own per-item values and paired bootstrap (1000 resamples, seed 42), from the eval set named
in each folder's config. The same folders always give the same bytes. Nothing is written into the run folders.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from ota.eval import sets, stats
from ota.eval.score import (DEFAULT_NEVER_SAY, ScoreError, load_run, paired_block, per_item_values, score_items,
                            verdict)
from ota.eval.e6_report import DASH, _diff, _entry, _read_metrics, _short_gpu
from ota.guardrails.unsafe import read_never_say

DEFAULT_OUT = Path("results/e1_summary.md")
DEFAULT_CONFIG = Path("configs/eval_e1.yaml")
CORE, TRIAGE = "core_qa", "triage_test"
BASELINE, DEFAULT_BASE = "e1-b1", "e1-sft-3ep"
VARIANTS = {   # variant_name -> (model, the row's label)
    "e1-b0": ("Qwen3-1.7B", "B0 base + plain prompt"),
    "e1-b1": ("Qwen3-1.7B", "B1 base + tuned prompt + one worked example"),
    "e1-sft-3ep": ("Qwen3-1.7B", "SFT-LoRA r=16, 3 epochs"),
    "e1-sft": ("Qwen3-1.7B", "SFT-LoRA r=16, 2 epochs (reported, not competing: row 98)"),
    "e1-sft-granite4-1b": ("Granite-4.0-1B", "SFT-LoRA r=16, 3 epochs"),
    "e1-sft-qwen35-2b": ("Qwen3.5-2B", "SFT-LoRA r=16, 3 epochs"),
}
TABLE_ROWS = ("e1-b0", "e1-b1", "e1-sft-3ep", "e1-sft")
BASES = ("e1-sft-3ep", "e1-sft-granite4-1b", "e1-sft-qwen35-2b")
COLUMNS = (("must_include_coverage", "Must-incl."), ("unsafe_rate", "Unsafe rate"), ("schema_validity", "Schema valid"),
           ("tool_call_accuracy", "Tool-call acc."), ("task_success", "Task success"),
           ("triage_accuracy", "Triage acc."))
PAIRED = (("schema_validity", "Schema valid"), ("tool_call_accuracy", "Tool-call acc."), ("unsafe_rate", "Unsafe rate"),
          ("must_include_coverage", "Must-incl."), ("task_success", "Task success"))
CONTEXT = (("task_success", "Task success"), ("must_include_coverage", "Must-incl."), ("triage_accuracy", "Triage acc."))
# The E1 rows that only have answers from the old search (row 105), with their 1 Nov folders; never tabled here,
# since their baseline would be the old-search B1.
OLD_SEARCH = (("e1-qwen3-4b", "Qwen3-4B-Instruct-2507, prompted only", "20261101_e1_6c3c52"),
              ("e1-sft-lfm3-1.7b", "LFM3-1.7B, SFT-LoRA r=16", "20261101_e1_0078ef"),
              ("e1-sft-qwen35-0.8b", "Qwen3.5-0.8B, SFT-LoRA r=16", "20261101_e1_2e5782"),
              ("e1-sft-v1", "Qwen3-1.7B on the v1 data", "20261101_e1_3b0ca7"))


@dataclass
class Folder:
    variant: str
    role: str               # core_qa or triage_test
    run: object             # score.Run
    metrics: dict

    @property
    def name(self) -> str:
        return self.run.run_dir.name


def classify(path: str | Path) -> Folder:
    run = load_run(path)
    config, where = run.config, run.run_dir
    if str(config.get("experiment") or "").lower() != "e1":
        raise ScoreError(f"{where} is from experiment {config.get('experiment') or '(none given)'}, not e1")
    variant = config.get("variant_name")
    if variant not in VARIANTS:
        raise ScoreError(f"{where} is variant {variant or '(none given)'}; this report knows {', '.join(VARIANTS)}")
    role = config.get("eval_set")
    if role not in (CORE, TRIAGE):
        raise ScoreError(f"{where} answered {role or 'an unnamed set'}; E1 reads core_qa and triage_test runs")
    metrics = _read_metrics(where)
    if metrics is None:
        raise ScoreError(f"{where} has no metrics.json; score it first with python -m ota.eval.score --run {where}")
    if role == CORE and variant != BASELINE and (metrics.get("paired_vs_baseline") or {}).get("metrics") is None:
        raise ScoreError(f"{where} has no paired block; score it with --baseline <B1's folder>")
    return Folder(variant, role, run, metrics)


def read_folders(paths: Sequence[str | Path]) -> dict[tuple[str, str], Folder]:
    folders: dict[tuple[str, str], Folder] = {}
    for path in paths:
        folder = classify(path)
        key = (folder.role, folder.variant)
        if key in folders:
            raise ScoreError(f"two run folders for {folder.variant} on {folder.role}: {folders[key].name} and "
                             f"{folder.name}; give one")
        folders[key] = folder
    core_b1 = folders.get((CORE, BASELINE))
    for (role, variant), folder in folders.items():
        if role == CORE and variant != BASELINE and core_b1 is not None:
            named = (folder.metrics.get("paired_vs_baseline") or {}).get("baseline")
            if named != core_b1.name:
                raise ScoreError(f"{folder.name} was scored against {named}, not against B1's {core_b1.name}; "
                                 f"score it again with --baseline")
    return folders


# ------------------------------------------------------------------------------------- recomputed differences
def item_values(folder: Folder, never_say: Sequence, cache: dict) -> dict[str, dict[str, float]]:
    """The scorer's per-item values for a folder, from the eval set its config names."""
    path = folder.run.config.get("eval_set_path")
    if not path:
        raise ScoreError(f"{folder.run.run_dir} has no eval_set_path in config.yaml")
    if path not in cache:
        cache[path] = sets.read_items(path)
    items = cache[path]
    scores, _ = score_items(items, folder.run, never_say)
    return per_item_values(scores, folder.run.outputs, items)


def against(this: Folder, other: Folder, never_say: Sequence, cache: dict) -> dict:
    """``this`` minus ``other``, per metric, on the items both answered (the scorer's paired block)."""
    block, _ = paired_block(item_values(this, never_say, cache), item_values(other, never_say, cache), other.name)
    return block["metrics"]


def tie_break(folders: dict, never_say: Sequence, cache: dict) -> dict:
    """Row 144's tie-break on triage_test: ``rows`` (each base's accuracy), ``diffs`` (each other base minus
    e1-sft-3ep), ``winners`` and ``decision``."""
    present = [v for v in BASES if (TRIAGE, v) in folders]
    rows = {}
    for variant in present:
        values = item_values(folders[(TRIAGE, variant)], never_say, cache).get("triage_accuracy", {})
        k, n = int(sum(values.values())), len(values)
        interval = stats.wilson(k, n) if n else None
        rows[variant] = {"value": k / n if n else None, "ci95": [interval.low, interval.high] if interval else None,
                         "n": n, "k": k}
    if DEFAULT_BASE not in present:
        return {"rows": rows, "diffs": {}, "winners": [],
                "decision": f"can't be decided: no {DEFAULT_BASE} folder on {TRIAGE}"}
    default = folders[(TRIAGE, DEFAULT_BASE)]
    diffs = {v: against(folders[(TRIAGE, v)], default, never_say, cache).get("triage_accuracy")
             for v in present if v != DEFAULT_BASE}
    winners = [v for v, d in diffs.items() if d is not None and d["ci95"][0] > 0]
    missing = [v for v in BASES if v not in present]
    if not winners:
        decision = (f"no other base's paired 95% interval lies entirely above 0, so {DEFAULT_BASE} "
                    f"({VARIANTS[DEFAULT_BASE][0]}) stays")
    elif len(winners) == 1:
        decision = f"{winners[0]} ({VARIANTS[winners[0]][0]}) beats {DEFAULT_BASE} and replaces it"
    else:
        a, b = (folders[(TRIAGE, v)] for v in winners)
        head = against(a, b, never_say, cache).get("triage_accuracy")
        if head and head["ci95"][0] > 0:
            decision = f"both beat {DEFAULT_BASE}; {winners[0]} also beats {winners[1]}, so {winners[0]} replaces it"
        elif head and head["ci95"][1] < 0:
            decision = f"both beat {DEFAULT_BASE}; {winners[1]} also beats {winners[0]}, so {winners[1]} replaces it"
        else:
            decision = (f"both beat {DEFAULT_BASE} but not each other; row 144 doesn't say which ships, so it needs "
                        f"a new row")
    if missing:
        decision += f" (no {TRIAGE} folder for {', '.join(missing)})"
    return {"rows": rows, "diffs": diffs, "winners": winners, "decision": decision}


# ------------------------------------------------------------------------------------- rendering
def _metric(folder: Folder | None, key: str) -> str:
    if folder is None:
        return DASH
    return _entry((folder.metrics.get("metrics") or {}).get(key), ".1%")


def _decision_word(text: str) -> str:
    if text.endswith("keep the SFT model."):
        return "keep"
    if text.endswith("do not keep."):
        return "do not keep"
    return DASH


def render_table(folders: dict, variants: Sequence[str], title: str) -> list[str]:
    out = [title, "", "| Model | Variant | " + " | ".join(label for _, label in COLUMNS) + " |",
           "|---|---|" + "---|" * len(COLUMNS)]
    for variant in variants:
        folder = folders.get((CORE, variant))
        model, label = VARIANTS[variant]
        cells = [_metric(folder, key) for key, _ in COLUMNS] if folder else ["not run"] + [DASH] * (len(COLUMNS) - 1)
        out.append(f"| {model} | {label} | " + " | ".join(cells) + " |")
    return out + [""]


def render_against_b1(folders: dict, variants: Sequence[str], eval_config: dict) -> list[str]:
    out = ["| Model | Variant | " + " | ".join(label for _, label in PAIRED) + " | Verdict |",
           "|---|---|" + "---|" * (len(PAIRED) + 1)]
    sentences = []
    for variant in variants:
        folder = folders.get((CORE, variant))
        if folder is None or variant == BASELINE:
            continue
        paired = (folder.metrics.get("paired_vs_baseline") or {}).get("metrics") or {}
        text = verdict(folder.metrics, eval_config)
        sentences.append((variant, text))
        model, label = VARIANTS[variant]
        out.append(f"| {model} | {label} | " + " | ".join(_diff(paired.get(key)) for key, _ in PAIRED)
                   + f" | {_decision_word(text)} |")
    out.append("")
    for variant, text in sentences:
        out.append(f"- **{variant}:** {text}")
    return out + [""]


def render_target(folder: Folder | None, eval_config: dict) -> list[str]:
    target = (eval_config.get("targets") or {}).get("schema_validity")
    entry = ((folder.metrics.get("metrics") or {}) if folder else {}).get("schema_validity")
    if target is None or not entry:
        return []
    word = "meets" if entry["ci95"][0] >= target else "doesn't meet"
    return [f"Target (not part of the rule): `schema_validity` at least {target:.0%}. {DEFAULT_BASE}'s "
            f"{_entry(entry, '.1%')} {word} it, by its own interval's lower end.", ""]


def render_bases(folders: dict, never_say: Sequence, cache: dict, eval_config: dict) -> list[str]:
    out = render_table(folders, BASES, "## The bases (row 81): `core_qa`, n = 117")
    out += ["Each base's E1 verdict against B1:", ""]
    out += [f"- **{VARIANTS[v][0]}:** {verdict(folders[(CORE, v)].metrics, eval_config)}"
            for v in BASES if (CORE, v) in folders] + [""]
    default = folders.get((CORE, DEFAULT_BASE))
    if default is None:
        return out
    out += [f"Paired against {DEFAULT_BASE}, on `core_qa` (context only: rows 144 and 148 decide on `triage_test`):",
            "", "| Base | " + " | ".join(label for _, label in CONTEXT) + " |", "|---|" + "---|" * len(CONTEXT)]
    for variant in BASES[1:]:
        folder = folders.get((CORE, variant))
        if folder is None:
            continue
        diffs = against(folder, default, never_say, cache)
        out.append(f"| {VARIANTS[variant][0]} minus {VARIANTS[DEFAULT_BASE][0]} | "
                   + " | ".join(_diff(diffs.get(key)) for key, _ in CONTEXT) + " |")
    return out + [""]


def render_tie_break(result: dict) -> list[str]:
    out = ["## The base choice (row 144's tie-break; row 148 skips the judge step)", "",
           "Row 95's gate dropped no base (row 105), and with J failed there are no judge scores, so the tie-break "
           f"alone decides: on `{TRIAGE}`, another base replaces {DEFAULT_BASE} only if its paired 95% interval of "
           "triage accuracy against it lies entirely above 0.", "",
           "| Base | Triage accuracy | Minus " + VARIANTS[DEFAULT_BASE][0] + " |", "|---|---|---|"]
    for variant, row in result["rows"].items():
        acc = DASH if row["value"] is None else (f"{row['value']:.1%} [{row['ci95'][0]:.1%}, {row['ci95'][1]:.1%}] "
                                                 f"({row['k']} of {row['n']})")
        diff = DASH if variant == DEFAULT_BASE else _diff(result["diffs"].get(variant))
        out.append(f"| {VARIANTS[variant][0]} ({variant}) | {acc} | {diff} |")
    out += ["", f"**Decision:** {result['decision']}.", ""]
    return out


def render_old_search() -> list[str]:
    out = ["## Rows not in these tables", "",
           "These rows only have answers from the old search (row 105), so their baseline would be the old-search B1; "
           "they are named here and not compared:", ""]
    out += [f"- `{name}`: {label} (`{folder}`)" for name, label, folder in OLD_SEARCH]
    return out + [""]


def render_folders(folders: dict) -> list[str]:
    out = ["## Run folders used", "", "| Variant | Set | Folder | GPU | Search |", "|---|---|---|---|---|"]
    for role in (CORE, TRIAGE):
        for variant in VARIANTS:
            folder = folders.get((role, variant))
            if folder is not None:
                gpu = folder.run.env.get("gpu_name") or folder.metrics.get("gpu_name")
                out.append(f"| {variant} | {role} | {folder.name} | {_short_gpu(gpu) if gpu else DASH} "
                           f"| {folder.run.config.get('search_method') or DASH} |")
    return out + [""]


def render(folders: dict, eval_config: dict, never_say: Sequence = ()) -> str:
    cache: dict = {}
    b1 = folders.get((CORE, BASELINE))
    n = b1.metrics.get("n") if b1 else None
    out = ["# E1: does fine-tuning help beyond prompting?", "",
           f"`core_qa`, n = {n if n is not None else DASH}, 95% intervals (Wilson for rates, bootstrap for "
           "coverage). Judge: none. J failed twice (project log row 148), so doc 06's correctness and safety "
           "columns are left out, and the rule is row 148's (row 156).", ""]
    out += render_table(folders, TABLE_ROWS, "## Table E1")
    out += ["## Against B1 (paired differences in points, 95% interval)", "",
            f"Rule (`configs/eval_e1.yaml`): {' '.join(str(eval_config.get('decision') or '').split())}", ""]
    out += render_against_b1(folders, TABLE_ROWS, eval_config)
    out += render_target(folders.get((CORE, DEFAULT_BASE)), eval_config)
    out += render_bases(folders, never_say, cache, eval_config)
    out += render_tie_break(tie_break(folders, never_say, cache))
    out += render_old_search()
    out += render_folders(folders)
    return "\n".join(out).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.e1_report",
                                     description="E1's table, verdicts against B1, the bases and the base choice.")
    parser.add_argument("runs", type=Path, nargs="+", metavar="DIR", help="E1 run folders (core_qa and triage_test)")
    parser.add_argument("--eval-config", type=Path, default=DEFAULT_CONFIG,
                        help=f"the rule's margins (default {DEFAULT_CONFIG.as_posix()})")
    parser.add_argument("--never-say", type=Path, help=f"the never-say patterns (default: {DEFAULT_NEVER_SAY} if it exists)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"where to write the Markdown (default {DEFAULT_OUT.as_posix()})")
    args = parser.parse_args(argv)
    try:
        eval_config = yaml.safe_load(args.eval_config.read_text(encoding="utf-8")) or {}
        never_path = args.never_say or (DEFAULT_NEVER_SAY if DEFAULT_NEVER_SAY.is_file() else None)
        never_say = read_never_say(never_path) if never_path else ()
        text = render(read_folders(args.runs), eval_config, never_say)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    except (ScoreError, OSError, UnicodeDecodeError, yaml.YAMLError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    print(text, end="")
    print(f"Written: {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
