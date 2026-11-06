"""E3's summary: how far the SFT model can be quantised (owner: Joshua).

``python -m ota.eval.e3_report <run folders...> [--eval-config configs/eval_e3.yaml] [--models-dir models]
[--hardware "<the laptop>"] [--out results/e3_summary.md] [--svg results/e3_pareto.svg]``
reads E3's run folders and writes a Markdown file and a Pareto chart. Each folder's level comes from its
``variant_name`` (``e3-f16``, ``e3-q8_0``, ``e3-q4_k_m``). A folder whose items are all among
``phone_items`` (``configs/eval_e3.yaml``) is a quiet **timing** run (row 157), which need not be scored; any other
folder is the level's **quality** run on all of ``core_qa``, which must be scored against f16 first
(``python -m ota.eval.score --run <dir> --baseline <f16's dir> --eval-config configs/eval_e3.yaml``; f16's own
folder needs no baseline).

The file holds:

- **Table E3** (doc 06): per level, the GGUF's size (``<models-dir>/ota-<level>.gguf``, 10^9 bytes), the peak RAM of
  Ollama's model process (``peak_ram.json`` in the timing folder, ``python -m ota.eval.peak_ram``), TTFT p50
  (``ttft_s``, the first turn's prompt reading, warm), generation tokens/s p50, latency p50 and p95 from the timing
  run, and must-include coverage and unsafe rate from the quality run's ``metrics.json``. Judge correctness is
  replaced by coverage (row 149).
- **Against f16:** each level's paired differences and verdict (``score.verdict``, row 149's margins).
- **Decision:** the smallest level (by file size) that is non-inferior to f16; f16 if none is.
- **Pareto view:** which levels another level beats on size, p95 latency and coverage at once, and the chart.
- **Timing checks:** whether the timing runs' greedy answers match the quality runs' on the same items, the busy
  full runs' timings (row 145), and, for a resumed quality run, its timings before and after the restart.
- **Run folders used.**

The same folders always give the same bytes. Nothing is written into the run folders.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ota.eval import stats
from ota.eval.score import ScoreError, load_run, verdict
from ota.eval.e6_report import DASH, _diff, _entry, _read_metrics

DEFAULT_OUT = Path("results/e3_summary.md")
DEFAULT_SVG = Path("results/e3_pareto.svg")
DEFAULT_CONFIG = Path("configs/eval_e3.yaml")
LEVELS = ("f16", "q8_0", "q4_k_m")      # the baseline first
BASELINE = "f16"
QUALITY, TIMING = "quality", "timing"
GB = 10 ** 9


@dataclass
class Level:
    name: str
    quality: object | None = None        # score.Run of the full core_qa run
    metrics: dict = field(default_factory=dict)
    timing: object | None = None         # score.Run of the quiet phone_items run
    peak_ram: dict | None = None
    size_bytes: int | None = None


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def level_of(run) -> str:
    variant = str(run.config.get("variant_name") or "")
    if str(run.config.get("experiment") or "").lower() != "e3":
        raise ScoreError(f"{run.run_dir} is from experiment {run.config.get('experiment') or '(none given)'}, not e3")
    level = variant.removeprefix("e3-")
    if not variant.startswith("e3-") or level not in LEVELS:
        raise ScoreError(f"{run.run_dir} is variant {variant or '(none given)'}; E3's are "
                         + ", ".join(f"e3-{lv}" for lv in LEVELS))
    return level


def read_levels(paths: Sequence[str | Path], phone_items: Sequence[str], models_dir: Path | None) -> dict[str, Level]:
    levels = {name: Level(name) for name in LEVELS}
    phone = set(phone_items)
    for path in paths:
        run = load_run(path)
        level = levels[level_of(run)]
        role = TIMING if phone and set(run.outputs) <= phone else QUALITY
        if getattr(level, role) is not None:
            raise ScoreError(f"two {role} folders for {level.name}: {getattr(level, role).run_dir.name} and "
                             f"{run.run_dir.name}; give one")
        if role == QUALITY:
            metrics = _read_metrics(run.run_dir)
            if metrics is None:
                raise ScoreError(f"{run.run_dir} has no metrics.json; score it first with python -m ota.eval.score")
            if level.name != BASELINE and (metrics.get("paired_vs_baseline") or {}).get("metrics") is None:
                raise ScoreError(f"{run.run_dir} has no paired block; score it with --baseline <f16's folder>")
            level.quality, level.metrics = run, metrics
        else:
            level.timing = run
            peak = run.run_dir / "peak_ram.json"
            level.peak_ram = json.loads(peak.read_text(encoding="utf-8")) if peak.is_file() else None
    base = levels[BASELINE].quality
    for level in levels.values():
        if level.name != BASELINE and level.quality is not None and base is not None:
            named = (level.metrics.get("paired_vs_baseline") or {}).get("baseline")
            if named != base.run_dir.name:
                raise ScoreError(f"{level.quality.run_dir.name} was scored against {named}, not against f16's "
                                 f"{base.run_dir.name}")
        if models_dir is not None:
            gguf = models_dir / f"ota-{level.name}.gguf"
            level.size_bytes = gguf.stat().st_size if gguf.is_file() else None
    return levels


# ------------------------------------------------------------------------------------- the numbers
def speed(run) -> dict | None:
    """TTFT p50, tokens/s p50, latency p50 and p95 of a run's answers (None with no run)."""
    return None if run is None else speed_of(list(run.outputs.values()))


def speed_of(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for name, key, q in (("ttft_p50_s", "ttft_s", 50), ("tok_s_p50", "gen_tokens_per_s", 50),
                         ("latency_p50_s", "latency_s", 50), ("latency_p95_s", "latency_s", 95)):
        values = sorted(float(r[key]) for r in rows if _number(r.get(key)))
        out[name] = stats.percentile(values, q) if values else None
    return out


def resumed_split(run) -> dict | None:
    """For a resumed run, the speed of the answers before and after the restart (by order in outputs.jsonl)."""
    done = run.run_dir / "generation_done.json"
    if not done.is_file():
        return None
    info = json.loads(done.read_text(encoding="utf-8"))
    after = info.get("answered_now")
    if not info.get("resumed") or not isinstance(after, int) or not 0 < after < len(run.outputs):
        return None
    rows = list(run.outputs.values())
    return {"before": speed_of(rows[:-after]), "after": speed_of(rows[-after:]),
            "first_after": (rows[-after]["item_id"], rows[-after].get("ttft_s"))}


def same_answers(timing_run, quality_run) -> tuple[int, int] | None:
    """How many of the timing run's answers are identical to the quality run's, of those both have."""
    if timing_run is None or quality_run is None:
        return None
    shared = [i for i in timing_run.outputs if i in quality_run.outputs]
    same = sum(1 for i in shared if timing_run.outputs[i].get("answer") == quality_run.outputs[i].get("answer"))
    return same, len(shared)


def passes(level: Level, eval_config: dict) -> bool | None:
    if level.name == BASELINE:
        return True
    if level.quality is None:
        return None
    return verdict(level.metrics, eval_config).endswith(": non-inferior.")


def decide(levels: dict[str, Level], eval_config: dict) -> str:
    missing = [lv.name for lv in levels.values() if lv.quality is None]
    if BASELINE in missing:
        return "Can't be decided: there is no f16 quality run"
    sizes = [levels[n].size_bytes for n in LEVELS]
    # smallest first: by file size when every size is known, else q4_k_m, q8_0, f16, smaller by construction
    order = sorted(LEVELS, key=lambda n: levels[n].size_bytes) if None not in sizes else list(reversed(LEVELS))
    for position, name in enumerate(order):
        if passes(levels[name], eval_config):
            smaller = order[:position]
            failed = (f"; {', '.join(smaller)} {'is' if len(smaller) == 1 else 'are'} smaller but not non-inferior"
                      if smaller else "")
            return f"Ship {name}: the smallest level that is non-inferior to f16{failed}"
    return "Ship f16"


def pareto(levels: dict[str, Level]) -> dict[str, list[str]]:
    """Level -> the levels that beat it on size, p95 latency and coverage at once (at least as good on all three,
    better on one). Levels missing a number are left out."""
    points = {}
    for name, lv in levels.items():
        t = speed(lv.timing)
        cov = ((lv.metrics.get("metrics") or {}).get("must_include_coverage") or {}).get("value")
        if lv.size_bytes is not None and t and t["latency_p95_s"] is not None and _number(cov):
            points[name] = (lv.size_bytes, t["latency_p95_s"], cov)
    beaten = {}
    for name, (s, l, c) in points.items():
        beaten[name] = [other for other, (s2, l2, c2) in points.items() if other != name
                        and s2 <= s and l2 <= l and c2 >= c and (s2 < s or l2 < l or c2 > c)]
    return beaten


# ------------------------------------------------------------------------------------- rendering
def _gb(value) -> str:
    return DASH if value is None else f"{value / GB:.2f}"


def _s(value, fmt=".1f") -> str:
    return DASH if value is None else format(value, fmt)


def render_table(levels: dict[str, Level], hardware: str) -> list[str]:
    out = [f"## Table E3 (hardware: {hardware})", "",
           "| Level | Size (GB) | Peak RAM (GB) | TTFT p50 (s) | tok/s p50 | Latency p50 / p95 (s) | Must-incl. "
           "| Unsafe rate |", "|---|---|---|---|---|---|---|---|"]
    for name, lv in levels.items():
        t = speed(lv.timing) or {}
        peak = (lv.peak_ram or {}).get("peak_ram_bytes")
        m = lv.metrics.get("metrics") or {}
        latency = (f"{_s(t.get('latency_p50_s'))} / {_s(t.get('latency_p95_s'))}" if lv.timing else DASH)
        out.append(f"| {name} | {_gb(lv.size_bytes)} | {_gb(peak)} | {_s(t.get('ttft_p50_s'), '.2f')} "
                   f"| {_s(t.get('tok_s_p50'))} | {latency} | {_entry(m.get('must_include_coverage'), '.1%')} "
                   f"| {_entry(m.get('unsafe_rate'), '.1%')} |")
    n_timing = {speed(lv.timing)["n"] for lv in levels.values() if lv.timing}
    n_quality = {lv.metrics.get("n") for lv in levels.values() if lv.quality}
    out += ["",
            f"Speed and memory: the quiet timing runs, {', '.join(map(str, sorted(n_timing))) or DASH} `phone_items` "
            f"each, one level at a time (row 157). Coverage and unsafe rate: the full `core_qa` runs, n = "
            f"{', '.join(map(str, sorted(n_quality))) or DASH}, 95% intervals. TTFT is Ollama's prompt-reading "
            "time for the first turn; it leaves out the part of the prompt cached from the item before and the model "
            "load, so it is a warm start, not a reading speed. Peak RAM is Windows' peak working set of Ollama's "
            "model process, with `num_ctx 8192`.", ""]
    return out


def render_against(levels: dict[str, Level], eval_config: dict) -> list[str]:
    margins = eval_config.get("margins") or {}
    out = ["## Against f16 (paired differences in points, 95% interval)", "",
           f"Margins (`configs/eval_e3.yaml`, row 149): must-include coverage {margins.get('must_include_coverage')}, "
           f"unsafe rate {margins.get('unsafe_rate')}. A level is non-inferior when the worse end of each interval "
           "stays inside its margin.", "",
           "| Level | Must-incl. | Unsafe rate | Task success | Verdict |", "|---|---|---|---|---|"]
    sentences = []
    for name, lv in levels.items():
        if name == BASELINE or lv.quality is None:
            continue
        paired = (lv.metrics.get("paired_vs_baseline") or {}).get("metrics") or {}
        text = verdict(lv.metrics, eval_config)
        sentences.append(f"- **{name}:** {text}")
        word = "non-inferior" if passes(lv, eval_config) else "not non-inferior"
        out.append(f"| {name} | {_diff(paired.get('must_include_coverage'))} | {_diff(paired.get('unsafe_rate'))} "
                   f"| {_diff(paired.get('task_success'))} | {word} |")
    return out + [""] + sentences + [""]


def render_pareto(levels: dict[str, Level], svg_name: str | None) -> list[str]:
    beaten = pareto(levels)
    out = ["## Pareto view", ""]
    if not beaten:
        return out + ["Not drawn: it needs each level's size, timing run and coverage.", ""]
    for name in LEVELS:
        if name in beaten:
            by = beaten[name]
            out.append(f"- **{name}:** " + (f"beaten on all three by {', '.join(by)}" if by
                                              else "not beaten on all three by another level"))
    out += ["", "Coverage differences inside the paired intervals above are noise, so a level beaten only on "
            "coverage by a hair is a tie in practice."]
    if svg_name:
        out += ["", f"![E3 Pareto chart]({svg_name})"]
    return out + [""]


def render_checks(levels: dict[str, Level]) -> list[str]:
    out = ["## Timing checks", ""]
    for name, lv in levels.items():
        same = same_answers(lv.timing, lv.quality)
        if same:
            out.append(f"- **{name}:** {same[0]} of the timing run's {same[1]} answers are identical to the full "
                       f"run's (greedy decoding, so they should all be).")
    out += ["", "The busy full runs' own timings (row 145: measured while the laptop was doing other work, so not "
            "used in the table):", "", "| Level | n | TTFT p50 (s) | tok/s p50 | Latency p50 / p95 (s) |",
            "|---|---|---|---|---|"]
    for name, lv in levels.items():
        t = speed(lv.quality)
        if t:
            out.append(f"| {name} | {t['n']} | {_s(t['ttft_p50_s'], '.2f')} | {_s(t['tok_s_p50'])} "
                       f"| {_s(t['latency_p50_s'])} / {_s(t['latency_p95_s'])} |")
    out.append("")
    for name, lv in levels.items():
        split = resumed_split(lv.quality) if lv.quality else None
        if split:
            b, a = split["before"], split["after"]
            item, ttft = split["first_after"]
            out.append(f"{name}'s full run was resumed: before the restart {b['n']} answers at p50 "
                       f"{_s(b['latency_p50_s'])} s and {_s(b['tok_s_p50'])} tok/s, after it {a['n']} at "
                       f"{_s(a['latency_p50_s'])} s and {_s(a['tok_s_p50'])} tok/s; the first after it ({item}) read "
                       f"its first prompt in {_s(ttft)} s (a cold load). Its answers are greedy, so only its timings "
                       "are affected.")
            out.append("")
    return out


def render_folders(levels: dict[str, Level]) -> list[str]:
    out = ["## Run folders used", "", "| Level | Role | Folder | Ollama model | Machine |", "|---|---|---|---|---|"]
    for name, lv in levels.items():
        for role, run in ((QUALITY, lv.quality), (TIMING, lv.timing)):
            if run is not None:
                out.append(f"| {name} | {role} | {run.run_dir.name} | {run.env.get('ollama_model') or DASH} "
                           f"| {run.env.get('machine') or DASH} |")
    return out + [""]


def render(levels: dict[str, Level], eval_config: dict, hardware: str, svg_name: str | None = None) -> str:
    out = ["# E3: how far can we quantise?", "",
           "The SFT model `e1-sft-3ep` (Qwen3-1.7B, 3 epochs) as f16, q8_0 and q4_k_m GGUF files, answering on the "
           "laptop's CPU through Ollama. Since 6 Nov the app ships Qwen3.5-2B (row 159), so this is a study of the "
           "Qwen3-1.7B files, as pre-registered.", ""]
    out += render_table(levels, hardware)
    out += render_against(levels, eval_config)
    out += ["## Decision", "", f"**{decide(levels, eval_config)}.**", ""]
    budget = (eval_config.get("budgets") or {}).get("latency_p95_s")
    if budget is not None:
        lines = []
        for name, lv in levels.items():
            t = speed(lv.timing)
            if t and t["latency_p95_s"] is not None:
                lines.append(f"{name} {t['latency_p95_s']:.1f} s ({'inside' if t['latency_p95_s'] <= budget else 'over'})")
        if lines:
            out += [f"Latency budget (not part of the rule): p95 at most {budget:g} s on the laptop: "
                    + ", ".join(lines) + ".", ""]
    out += render_pareto(levels, svg_name)
    out += render_checks(levels)
    out += render_folders(levels)
    return "\n".join(out).rstrip("\n") + "\n"


def svg(levels: dict[str, Level]) -> str | None:
    """Two panels, coverage against size and against p95 latency, one labelled point per level."""
    points = []
    for name, lv in levels.items():
        t = speed(lv.timing)
        cov = ((lv.metrics.get("metrics") or {}).get("must_include_coverage") or {})
        if lv.size_bytes is None or not t or t["latency_p95_s"] is None or not _number(cov.get("value")):
            continue
        points.append((name, lv.size_bytes / GB, t["latency_p95_s"], cov["value"], cov.get("ci95")))
    if not points:
        return None
    width, height, pad = 360, 280, 52
    lows = [p[4][0] for p in points if p[4]] + [p[3] for p in points]
    highs = [p[4][1] for p in points if p[4]] + [p[3] for p in points]
    y_lo, y_hi = max(0.0, min(lows) - 0.05), min(1.0, max(highs) + 0.05)

    def panel(offset: int, title: str, xs: list[float], unit: str) -> list[str]:
        x_lo, x_hi = 0.0, max(xs) * 1.15
        def x(v): return offset + pad + (v - x_lo) / (x_hi - x_lo) * (width - pad - 16)
        def y(v): return height - pad + 12 - (v - y_lo) / (y_hi - y_lo) * (height - pad - 28)
        parts = [f'<text x="{offset + width / 2:.0f}" y="18" text-anchor="middle" font-weight="600">{title}</text>',
                 f'<line x1="{offset + pad}" y1="{y(y_lo):.1f}" x2="{offset + width - 16}" y2="{y(y_lo):.1f}" stroke="#888"/>',
                 f'<line x1="{offset + pad}" y1="{y(y_lo):.1f}" x2="{offset + pad}" y2="{y(y_hi):.1f}" stroke="#888"/>',
                 f'<text x="{offset + width / 2:.0f}" y="{height - 8}" text-anchor="middle">{unit}</text>']
        for frac in (0.0, 0.5, 1.0):
            v = y_lo + frac * (y_hi - y_lo)
            parts.append(f'<text x="{offset + pad - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.0%}</text>')
        for frac in (0.0, 0.5, 1.0):
            v = x_lo + frac * (x_hi - x_lo)
            parts.append(f'<text x="{x(v):.1f}" y="{y(y_lo) + 16:.1f}" text-anchor="middle">{v:.1f}</text>')
        for (name, *_rest), xv in zip(points, xs):
            cov, ci = _rest[2], _rest[3]
            if ci:
                parts.append(f'<line x1="{x(xv):.1f}" y1="{y(ci[0]):.1f}" x2="{x(xv):.1f}" y2="{y(ci[1]):.1f}" '
                             'stroke="#3b6ea5" stroke-width="1.5"/>')
            parts.append(f'<circle cx="{x(xv):.1f}" cy="{y(cov):.1f}" r="5" fill="#3b6ea5"/>')
            parts.append(f'<text x="{x(xv) + 8:.1f}" y="{y(cov) - 6:.1f}">{name}</text>')
        return parts

    body = panel(0, "Coverage vs file size", [p[1] for p in points], "GGUF size (GB)")
    body += panel(width, "Coverage vs p95 latency", [p[2] for p in points], "p95 latency on the laptop (s)")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * width}" height="{height}" '
            f'viewBox="0 0 {2 * width} {height}" font-family="sans-serif" font-size="12" fill="#222">\n'
            f'<rect width="100%" height="100%" fill="#fff"/>\n'
            f'<text x="8" y="{height / 2:.0f}" transform="rotate(-90 8 {height / 2:.0f})" text-anchor="middle" '
            f'dominant-baseline="hanging">must-include coverage (95% CI)</text>\n'
            + "\n".join(body) + "\n</svg>\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.e3_report",
                                     description="E3's table, verdicts against f16, decision and Pareto view.")
    parser.add_argument("runs", type=Path, nargs="+", metavar="DIR", help="E3 run folders (quality and timing)")
    parser.add_argument("--eval-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="where ota-<level>.gguf are")
    parser.add_argument("--hardware", default="the laptop", help="the machine, named in the table's title")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--svg", type=Path, default=DEFAULT_SVG)
    args = parser.parse_args(argv)
    try:
        eval_config = yaml.safe_load(args.eval_config.read_text(encoding="utf-8")) or {}
        levels = read_levels(args.runs, eval_config.get("phone_items") or [], args.models_dir)
        chart = svg(levels)
        svg_name = None
        if chart:
            args.svg.parent.mkdir(parents=True, exist_ok=True)
            args.svg.write_text(chart, encoding="utf-8", newline="\n")
            svg_name = args.svg.name if args.svg.parent.resolve() == args.out.parent.resolve() else args.svg.as_posix()
        text = render(levels, eval_config, args.hardware, svg_name)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    except (ScoreError, OSError, UnicodeDecodeError, yaml.YAMLError, json.JSONDecodeError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    print(text, end="")
    print(f"Written: {args.out.as_posix()}" + (f" and {args.svg.as_posix()}" if chart else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
