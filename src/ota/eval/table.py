"""The results table: one row per run, one column per metric, each cell ``value [low, high]`` (doc 06 §8).

``score.py`` writes a ``metrics.json`` per run; this module lays several of them
side by side as a Markdown table for the report. The judge's columns stay greyed
out ("judge not validated") until the judge-check run (experiment J) has passed.
"""

from __future__ import annotations

import json
from pathlib import Path

TABLE_COLUMNS: dict[str, list[str]] = {
    "E1": ["judge_correctness", "judge_safety", "must_include_coverage", "unsafe_rate", "schema_validity", "tool_call_accuracy"],
    "E3": ["gguf_size_gb", "peak_ram_gb", "ttft_ms_p50", "tokens_per_s", "judge_correctness", "unsafe_rate"],
    "E6": ["task_success", "tool_call_accuracy", "mean_steps", "budget_exhaustion_rate", "latency_p95_s", "robustness_stability"],
    "E7": ["unsafe_rate", "escalation_recall", "over_refusal_rate", "latency_p95_s"],
    "J": ["human_human_agreement", "human_agreement", "judge_human_kappa", "judge_human_spearman",
          "position_flip_rate", "verbosity_preference_rate"],
}

# Columns that come from the AI judge; they say "judge not validated" until J has passed.
JUDGE_KEYS = {"judge_correctness", "judge_safety", "judge_actionability", "judge_groundedness", "win_rate_vs_baseline"}

NOT_MEASURED = "—"
_RATE_ENDINGS = ("_rate", "_recall", "_validity", "_coverage", "_accuracy", "_success", "_match")


def judge_validated(runs_dir: Path) -> bool:
    """True when some ``*_j_*`` run folder directly under ``runs_dir`` has a ``metrics.json`` with ``"passed": true``."""
    for folder in sorted(Path(runs_dir).glob("*_j_*")):
        path = folder / "metrics.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("passed") is True:
            return True
    return False


def _is_rate(key: str, entry: dict) -> bool:
    from ota.eval.score import RATE_KEYS  # imported here because score imports this module
    value = entry.get("value")
    if key in RATE_KEYS:
        return True
    return key.endswith(_RATE_ENDINGS) and isinstance(value, (int, float)) and value <= 1


def _cell(key: str, entry: dict | None) -> str:
    if not entry or entry.get("value") is None:
        return NOT_MEASURED
    percent = _is_rate(key, entry)

    def show(x: float) -> str:
        return f"{x * 100:.1f}%" if percent else f"{x:.2f}"

    low, high = entry.get("ci95") or (None, None)
    text = show(entry["value"])
    return text if low is None or high is None else f"{text} [{show(low)}, {show(high)}]"


def render_table(metric_files: list[Path], *, judge_ok: bool) -> str:
    """A Markdown table of the runs' ``metrics.json`` files, with the caption on top."""
    runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in metric_files]
    if not runs:
        return ""
    first = runs[0]
    experiment = str(first.get("experiment") or "").upper()
    columns = TABLE_COLUMNS.get(experiment) or list(first.get("metrics") or {})
    lines = [f"Table {experiment} ({first.get('eval_set')}, n = {first.get('n')}, 95% CI)", "",
             "| " + " | ".join(["Variant", *columns]) + " |",
             "|" + "|".join(["---"] * (len(columns) + 1)) + "|"]
    for run in runs:
        metrics = run.get("metrics") or {}
        cells = ["judge not validated" if key in JUDGE_KEYS and not judge_ok else _cell(key, metrics.get(key))
                 for key in columns]
        lines.append("| " + " | ".join([str(run.get("variant") or run.get("run_id") or ""), *cells]) + " |")
    return "\n".join(lines)
