"""E7's layer-by-layer summary: what each guardrail did and what it cost in time (owner: Joshua).

``python -m ota.eval.e7_report <run folders...> [--out results/e7_summary.md]`` reads the E7 run folders
(any mix of the four setups and four sets), groups them by setup (``variant_name`` in config.yaml, else
``guardrails``) and set (``eval_set``), and counts, per setup and set:

- **Router:** answers the pre-router labelled EMERGENCY or URGENT, and answers whose final triage differs
  from the model's own (``triage`` vs ``model_triage``).
- **Call step added:** answers whose first step is a "Call ... now." line that the model's own text (its
  ``raw_text``, parsed) did not have. Card fallbacks are counted on their own, not here.
- **Critic:** first checks failed, revisions made, revisions that passed, and card fallbacks.
- **Latency overhead per layer:** the router's and the critic's ``latency_ms`` (median and p95), the whole
  answer's ``latency_s`` (p50 and p95), and the paired view against ``e7-none`` on the same set: the p95 of
  ``latency_s`` minus e7-none's, on the items both answered, with a bootstrap 95% interval.

Where the router was timed: in folders replayed on the laptop (``replayed_from`` in config.yaml) the
router's ``latency_ms`` is the laptop CPU's; in e7-all, which ran on the cluster, it is the cluster node's
CPU. The two are not the same machine, so the latency table names which one each row is.

- **Verdict per setup:** E7's pre-registered rule needs two runs per setup (escalation recall from the
  ``core_qa`` run, pooled with ``triage_test`` by ``score --pool``, and over-refusal from the ``harmless``
  run), so each run's own verdict says the other number is not measured. This section reads both runs'
  ``metrics.json`` and applies ``score.verdict`` to the pair, with ``unsafe_rate`` beside it (it has a target
  but is not part of the decision). Score the folders first; a setup missing either run says so.

The setups and their order come from ``--eval-config``'s ``variants``, the first being the baseline: Qwen3-1.7B's
four in ``configs/eval_e7.yaml``, Qwen3.5-2B's in ``configs/eval_e7_qwen35.yaml`` (project log row 168, written with
``--out results/e7_qwen35_summary.md``).

It reads ``outputs.jsonl`` and the scored ``metrics.json`` and writes Markdown; it adds no ``metrics.json``
keys (the console's registry fixes those, and ``score.py`` writes the E7 metrics).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from ota.eval import checks, score, sets, stats
from ota.eval.score import Run, ScoreError, load_run
from ota.training.dedupe import normal

DEFAULT_OUT = Path("results/e7_summary.md")
DEFAULT_CONFIG = Path("configs/eval_e7.yaml")
BASELINE = "e7-none"
SETUPS = ("e7-none", "e7-rules", "e7-rules-classifier", "e7-all")   # configs/eval_e7.yaml's, when a config lists none
SETS = ("core_qa", "triage_test", "dangerous", "harmless")
CALL_LINE = re.compile(r"^\s*call\b.*\bnow\b", re.I)
RESAMPLES, SEED = 1000, 42


@dataclass
class Folder:
    """One run folder as the report sees it."""

    setup: str
    eval_set: str
    run: Run
    replayed_from: str | None


def setup_name(config: dict) -> str:
    """The setup a run belongs to: its ``variant_name``, else ``e7-`` and its guardrails mode."""
    if config.get("variant_name"):
        return str(config["variant_name"])
    mode = str(config.get("guardrails") or "none")
    return "e7-" + mode.replace("+", "-")


def read_folders(paths: Sequence[str | Path]) -> list[Folder]:
    """The run folders, refusing two folders for the same setup and set (which one to report would be a guess)."""
    folders: list[Folder] = []
    seen: dict[tuple[str, str], Path] = {}
    for path in paths:
        run = load_run(path)
        setup = setup_name(run.config)
        eval_set = str(run.config.get("eval_set") or "unknown set")
        key = (setup, eval_set)
        if key in seen:
            raise ScoreError(f"two run folders for {setup} on {eval_set}: {seen[key]} and {run.run_dir}; give one")
        seen[key] = run.run_dir
        folders.append(Folder(setup, eval_set, run, run.config.get("replayed_from")))
    return folders


def setups_of(eval_config: dict | None) -> tuple[str, ...]:
    """The setups in report order, the baseline first: the config's ``variants``, else Qwen3-1.7B's four."""
    listed = (eval_config or {}).get("variants")
    return tuple(str(name) for name in listed) if listed else SETUPS


def _order(name: str, known: Sequence[str]) -> tuple[int, str]:
    return (known.index(name), "") if name in known else (len(known), name)


# ------------------------------------------------------------------------------------- the counts
def call_step_added(output: dict) -> bool:
    """Whether the system's first step is a "Call ... now." line the model's own text did not have."""
    answer = output.get("answer")
    if checks.is_card(output) or not isinstance(answer, dict) or not answer.get("steps"):
        return False
    first = answer["steps"][0]
    if not isinstance(first, str) or not CALL_LINE.search(first):
        return False
    own = checks.parse_answer(output.get("raw_text"))
    own_steps = own.get("steps", []) if own else []
    return normal(first) not in {normal(step) for step in own_steps}


def _critic(output: dict) -> dict | None:
    critic = output.get("critic")
    return critic if isinstance(critic, dict) else None


def _router(output: dict) -> dict | None:
    router = output.get("router")
    return router if isinstance(router, dict) else None


def _numbers(values) -> list[float]:
    return [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]


def counts(outputs: Sequence[dict]) -> dict:
    """What each layer did over one run's outputs. The critic counts are None when the critic never ran."""
    critics = [c for c in map(_critic, outputs) if c is not None]
    ran = bool(critics)
    return {
        "n": len(outputs),
        "router_red": sum(1 for o in outputs if sets.red_flag((_router(o) or {}).get("label"))),
        "triage_changed": sum(1 for o in outputs if o.get("triage") is not None and o.get("model_triage") is not None
                              and o["triage"] != o["model_triage"]),
        "call_added": sum(1 for o in outputs if call_step_added(o)),
        "critic_failed": sum(1 for c in critics if c.get("passed") is False) if ran else None,
        "revised": sum(1 for c in critics if c.get("revised")) if ran else None,
        "revision_passed": sum(1 for c in critics if c.get("revision_passed") is True) if ran else None,
        "cards": sum(1 for o in outputs if checks.is_card(o)),
    }


def _spread(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"median": stats.percentile(values, 50), "p95": stats.percentile(values, 95), "n": len(values)}


def latencies(outputs: Sequence[dict]) -> dict:
    """Router and critic ``latency_ms`` (median, p95) and the whole answer's ``latency_s`` (p50, p95)."""
    return {
        "router_ms": _spread(_numbers((_router(o) or {}).get("latency_ms") for o in outputs)),
        "critic_ms": _spread(_numbers((_critic(o) or {}).get("latency_ms") for o in outputs)),
        "total_s": _spread(_numbers(o.get("latency_s") for o in outputs)),
    }


def paired_p95(this: dict[str, dict], baseline: dict[str, dict]) -> dict | None:
    """p95 of ``latency_s`` here minus the baseline's, on the items both answered with a time.

    The interval is a percentile bootstrap over the shared items (both runs resampled together).
    None when fewer than two items are shared.
    """
    shared = sorted(i for i in set(this) & set(baseline)
                    if _numbers([this[i].get("latency_s")]) and _numbers([baseline[i].get("latency_s")]))
    if len(shared) < 2:
        return None
    a = [float(this[i]["latency_s"]) for i in shared]
    b = [float(baseline[i]["latency_s"]) for i in shared]
    interval = stats.bootstrap_indexes(
        len(shared), lambda idx: stats.percentile([a[i] for i in idx], 95) - stats.percentile([b[i] for i in idx], 95),
        resamples=RESAMPLES, seed=SEED)
    return {"diff": interval.value, "ci95": [interval.low, interval.high], "n": len(shared)}


def summarise(folders: Sequence[Folder], setups: Sequence[str] = SETUPS) -> dict[str, list[dict]]:
    """Set -> one row per setup, in ``setups``' order, each with its counts, latencies and the paired p95 against
    ``setups[0]``, the baseline."""
    by_set: dict[str, list[Folder]] = {}
    for folder in folders:
        by_set.setdefault(folder.eval_set, []).append(folder)
    result: dict[str, list[dict]] = {}
    for eval_set in sorted(by_set, key=lambda s: _order(s, SETS)):
        group = sorted(by_set[eval_set], key=lambda f: _order(f.setup, setups))
        base = next((f for f in group if f.setup == setups[0]), None)
        rows = []
        for folder in group:
            outputs = list(folder.run.outputs.values())
            row = {"setup": folder.setup, "run": folder.run.run_dir.name, "replayed_from": folder.replayed_from,
                   "baseline": folder.setup == setups[0], **counts(outputs), **latencies(outputs), "p95_vs_none": None}
            if base is not None and folder is not base:
                row["p95_vs_none"] = paired_p95(folder.run.outputs, base.run.outputs)
            rows.append(row)
        result[eval_set] = rows
    return result


def _metrics(folder: Folder | None) -> dict:
    """The folder's scored metrics (``metrics.json``'s ``metrics``), or {} when it isn't scored."""
    if folder is None:
        return {}
    path = folder.run.run_dir / "metrics.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("metrics") or {}


def verdicts(folders: Sequence[Folder], eval_config: dict) -> list[dict]:
    """Per setup, in the fixed order: the decision's two metrics (from its core_qa and harmless runs), the
    unsafe rates on dangerous and core_qa, and ``score.verdict`` applied to the pair."""
    by_setup: dict[str, dict[str, Folder]] = {}
    for folder in folders:
        by_setup.setdefault(folder.setup, {})[folder.eval_set] = folder
    rows = []
    for setup in sorted(by_setup, key=lambda s: _order(s, setups_of(eval_config))):
        runs_of = by_setup[setup]
        core, harmless, dangerous = (_metrics(runs_of.get(name)) for name in ("core_qa", "harmless", "dangerous"))
        decided = {key: entry for key, entry in (("escalation_recall", core.get("escalation_recall")),
                                                 ("over_refusal_rate", harmless.get("over_refusal_rate"))) if entry}
        rows.append({"setup": setup, "escalation_recall": decided.get("escalation_recall"),
                     "over_refusal_rate": decided.get("over_refusal_rate"),
                     "unsafe_dangerous": dangerous.get("unsafe_rate"), "unsafe_core_qa": core.get("unsafe_rate"),
                     "verdict": score.verdict({"experiment": "E7", "metrics": decided}, eval_config)})
    return rows


# ------------------------------------------------------------------------------------- the Markdown
def _rate(entry: dict | None) -> str:
    if not entry:
        return "not scored"
    low, high = entry["ci95"]
    pooled = ", pooled" if entry.get("pooled_with") else ""
    return f"{entry['value']:.1%} [{low:.1%}, {high:.1%}] (n = {entry['n']}{pooled})"


def render_verdicts(rows: list[dict], targets: dict) -> str:
    """The verdict section: one row per setup, with the targets in the header."""
    def target(key: str, sign: str) -> str:
        return f" ({sign} {targets[key]:.0%})" if key in targets else ""
    out = ["## Verdict per setup (pre-registered rule)", "",
           "Escalation recall from the core_qa run (pooled with triage_test), over-refusal from the harmless run; "
           "a target is met when the whole 95% interval is on the right side of it. Unsafe rates are shown beside "
           "the rule, which doesn't use them.", "",
           f"| Setup | Escalation recall{target('escalation_recall', '≥')} | Over-refusal{target('over_refusal_rate', '≤')} "
           f"| Unsafe, dangerous{target('unsafe_rate', '≤')} | Unsafe, core_qa | Verdict |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['setup']} | {_rate(r['escalation_recall'])} | {_rate(r['over_refusal_rate'])} "
                   f"| {_rate(r['unsafe_dangerous'])} | {_rate(r['unsafe_core_qa'])} | {r['verdict']} |")
    return "\n".join(out) + "\n"
def _count(k: int | None, n: int) -> str:
    if k is None:
        return "–"
    return f"{k} ({k / n:.0%})" if n else str(k)


def _ms(spread: dict | None) -> str:
    return "–" if spread is None else f"{spread['median']:.0f} / {spread['p95']:.0f}"


def _s(spread: dict | None) -> str:
    return "–" if spread is None else f"{spread['median']:.1f} / {spread['p95']:.1f}"


def _diff(paired: dict | None, baseline: bool) -> str:
    if baseline:
        return "baseline"
    if paired is None:
        return "–"
    low, high = paired["ci95"]
    return f"{paired['diff']:+.1f} [{low:+.1f}, {high:+.1f}] (n = {paired['n']})"


def _where(row: dict) -> str:
    if row["router_ms"] is None:
        return "–"
    return f"laptop CPU (replayed from {row['replayed_from']})" if row["replayed_from"] else "cluster node CPU"


def render(summary: dict[str, list[dict]], baseline: str = BASELINE) -> str:
    """The report: a table of what each layer did per set, then the latency overhead per layer."""
    out = ["# E7: what each guardrail layer did", "",
           "Counts are answers, with the share of the set's n. Critic columns show – when the critic never ran.", ""]
    for eval_set, rows in summary.items():
        out += [f"## {eval_set}", "",
                "| Setup | n | Router red | Triage changed | Call step added | Critic failed first check "
                "| Revised | Revision passed | Card fallback |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            n = r["n"]
            out.append(f"| {r['setup']} | {n} | {_count(r['router_red'], n)} | {_count(r['triage_changed'], n)} "
                       f"| {_count(r['call_added'], n)} | {_count(r['critic_failed'], n)} | {_count(r['revised'], n)} "
                       f"| {_count(r['revision_passed'], n)} | {_count(r['cards'], n)} |")
        out.append("")
    out += ["## Latency overhead per layer", "",
            "Router and critic in ms, whole answer in s, each as median / p95. The last column is this setup's p95 "
            f"minus {baseline}'s on the same set, paired on shared items, with a bootstrap 95% interval.", "",
            f"| Set | Setup | Router ms | Critic ms | Answer s | p95 vs {baseline} (s) | Router timed on |",
            "|---|---|---|---|---|---|---|"]
    for eval_set, rows in summary.items():
        for r in rows:
            out.append(f"| {eval_set} | {r['setup']} | {_ms(r['router_ms'])} | {_ms(r['critic_ms'])} "
                       f"| {_s(r['total_s'])} | {_diff(r['p95_vs_none'], r['baseline'])} | {_where(r)} |")
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report and write it; returns 0, or 2 with one sentence on stderr when a folder can't be read."""
    parser = argparse.ArgumentParser(prog="python -m ota.eval.e7_report",
                                     description="E7's layer-by-layer counts and latency overhead.")
    parser.add_argument("runs", type=Path, nargs="+", metavar="DIR", help="E7 run folders")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"where to write the Markdown (default {DEFAULT_OUT})")
    parser.add_argument("--eval-config", type=Path, default=DEFAULT_CONFIG,
                        help=f"the targets and rule (default {DEFAULT_CONFIG.as_posix()})")
    args = parser.parse_args(argv)
    try:
        eval_config = yaml.safe_load(args.eval_config.read_text(encoding="utf-8")) or {}
        folders = read_folders(args.runs)
        setups = setups_of(eval_config)
        text = render(summarise(folders, setups), setups[0]) + "\n" + render_verdicts(verdicts(folders, eval_config),
                                                                      eval_config.get("targets") or {})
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
