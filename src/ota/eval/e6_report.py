"""E6's summary: which design to keep, and how much of the result is the harness rather than the model (owner: Joshua).

``python -m ota.eval.e6_report <run folders...> [--eval-config configs/eval_e6.yaml] [--out results/e6_summary.md]``
reads E6's run folders and writes one Markdown file. Each folder's slot comes from its ``config.yaml``:
``design`` (agent or routing), the model (``adapter`` null is the base model, anything else the SFT model),
``eval_set`` (core_qa or robustness) and ``backend`` (an ``ollama`` run is a laptop timing run, whatever its set).
The core_qa and robustness runs must be scored first (``python -m ota.eval.score``); the timing runs need not be,
since only their ``latency_s`` is read. Two folders for one slot, a folder from another experiment, an unscored
core_qa or robustness folder and an unknown design are refused; a slot with no folder is shown as not run.

The file holds:

- **Table E6:** per design and model, task success, tool-call accuracy, mean steps, the budget-exhausted rate and
  the cluster p95 latency from ``metrics.json``, and robustness stability from that design and model's robustness
  run, followed by the robustness block itself (whichever of its keys the scorer wrote).
- **Harness vs model:** four paired differences in task success on the core_qa items both runs answered (paired
  bootstrap, 1000 resamples, seed 42): the design's effect with each model and the model's effect with each design.
- **Laptop timing:** p50 and p95 of ``latency_s`` per timing run, and the machine from ``env.txt``.
- **Decision:** the pre-registered rule (project log row 153). Routing / SFT is the baseline; the agent design is
  chosen only if its paired 95% interval of task success against routing / SFT lies entirely above 0 and its laptop
  p95 is within ``budgets.latency_p95_s``. The agent's timing is only needed when the first half holds, since
  otherwise the agent can't be chosen whatever its speed.
- **Trajectories:** two items picked by a fixed rule for hand annotation, with every trace line: a clean one from
  agent / SFT and one that went wrong from agent / base.
- **Run folders used:** each folder, its slot and the hardware it ran on.

The same folders always give the same bytes: no dates, folder names rather than paths, and a seeded bootstrap.
It reads ``outputs.jsonl``, ``traces.jsonl``, ``conversations.jsonl`` and the scored ``metrics.json`` and adds no
``metrics.json`` keys.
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

from ota.eval import sets, stats
from ota.eval.score import RESAMPLES, SEED, Run, ScoreError, load_run

DEFAULT_OUT = Path("results/e6_summary.md")
ANNOTATIONS = "results/e6_trajectories.md"   # the two trajectories' notes, written by hand, never by this report
DEFAULT_CONFIG = Path("configs/eval_e6.yaml")
DESIGNS = ("agent", "routing")
MODELS = {"sft": "SFT", "base": "base"}
CORE, ROBUSTNESS, TIMING = "core_qa", "robustness", "timing"
LAPTOP_BACKEND = "ollama"
ROWS = (("agent", "sft"), ("agent", "base"), ("routing", "sft"), ("routing", "base"))
CHALLENGER, BASELINE = ("agent", "sft"), ("routing", "sft")
PERTURBATIONS = ("typos", "units", "missing_country")
ARGS_CHARS = 150      # a trace line's args, as compact JSON, are cut to this in the trajectories
DASH = "—"            # a value the folder doesn't have

# The four paired differences: (effect, held fixed, this, minus that), each a (design, model) pair on core_qa.
EFFECTS = (
    ("design", "SFT", ("routing", "sft"), ("agent", "sft")),
    ("design", "base", ("routing", "base"), ("agent", "base")),
    ("model", "agent", ("agent", "sft"), ("agent", "base")),
    ("model", "routing", ("routing", "sft"), ("routing", "base")),
)

# The decision's cases.
AGENT, ROUTING_BETTER, NO_DIFFERENCE, OVER_LATENCY, UNDECIDED = (
    "agent", "routing better", "no difference", "agent over the latency line", "can't decide yet")

CLEAN_RULE = ("the agent / SFT item with the lowest id whose task succeeded, that took 2 or more model turns, "
              "and whose every tool call worked (ok true)")
WRONG_RULE = "the agent / base item with the lowest id whose budget ran out (budget_exhausted true)"
WRONG_FALLBACK = ("no agent / base item ran out of budget, so the fallback: the agent / base item with the lowest id "
                  "whose task failed")


@dataclass
class Folder:
    """One run folder and the slot it fills."""

    role: str               # core_qa, robustness or timing
    design: str             # agent or routing
    model: str | None       # sft or base; None for a timing run, whose model its config names
    run: Run
    metrics: dict           # its metrics.json, or {} for a timing run that wasn't scored

    @property
    def slot(self) -> tuple[str, str, str | None]:
        return (self.role, self.design, self.model)


def slot_name(role: str, design: str, model: str | None = None) -> str:
    """A slot as the report names it: "agent / SFT on core_qa", or "laptop timing, routing"."""
    if role == TIMING:
        return f"laptop timing, {design}"
    return f"{design} / {MODELS[model]} on {role}"


# ------------------------------------------------------------------------------------- reading the folders
def _read_metrics(run_dir: Path) -> dict | None:
    path = run_dir / "metrics.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ScoreError(f"{path} is not valid JSON ({err})") from None
    if not isinstance(data, dict):
        raise ScoreError(f"{path} must hold a JSON object")
    return data


def classify(run: Run) -> Folder:
    """The slot a run folder fills; a ScoreError for a folder E6 can't use."""
    config, where = run.config, run.run_dir
    experiment = str(config.get("experiment") or "")
    if experiment.lower() != "e6":
        raise ScoreError(f"{where} is from experiment {experiment or '(none given)'}, not e6")
    backend = str(config.get("backend") or "")
    if backend == "groq":
        raise ScoreError(f"{where} is the frontier run on groq, which this report doesn't cover")
    design = config.get("design")
    if design not in DESIGNS:
        raise ScoreError(f"{where} has design {design or '(none given)'} in config.yaml; E6's designs are agent "
                         f"and routing")
    if backend == LAPTOP_BACKEND:
        return Folder(TIMING, design, None, run, _read_metrics(where) or {})
    role = config.get("eval_set")
    if role not in (CORE, ROBUSTNESS):
        raise ScoreError(f"{where} answered {role or 'an unnamed set'}; E6 reads core_qa and robustness runs, and "
                         f"laptop timing runs on {LAPTOP_BACKEND}")
    metrics = _read_metrics(where)
    if metrics is None:
        raise ScoreError(f"{where} has no metrics.json; score it first with python -m ota.eval.score --run {where}")
    unfilled = sum(1 for output in run.outputs.values() if not isinstance(output.get("task_success"), bool))
    if unfilled:
        raise ScoreError(f"{unfilled} of the {len(run.outputs)} answers in {where} have no task_success; score it "
                         f"with python -m ota.eval.score --run {where}")
    model = "base" if config.get("adapter") in (None, "", "none") else "sft"
    return Folder(role, design, model, run, metrics)


def read_folders(paths: Sequence[str | Path]) -> dict[tuple, Folder]:
    """Slot -> folder, refusing two folders for one slot (which one to report would be a guess)."""
    folders: dict[tuple, Folder] = {}
    for path in paths:
        folder = classify(load_run(path))
        if folder.slot in folders:
            raise ScoreError(f"two run folders for {slot_name(*folder.slot)}: {folders[folder.slot].run.run_dir} "
                             f"and {folder.run.run_dir}; give one")
        folders[folder.slot] = folder
    return folders


# ------------------------------------------------------------------------------------- the numbers
def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def outcomes(folder: Folder) -> dict[str, float]:
    """Item id -> task success as 1 or 0, from outputs.jsonl."""
    return {item_id: float(output["task_success"]) for item_id, output in folder.run.outputs.items()
            if isinstance(output.get("task_success"), bool)}


def paired(this: Folder | None, other: Folder | None) -> dict | None:
    """Task success here minus the other run's, on the items both answered: ``diff``, ``ci95`` and ``n``.

    None when either folder is missing or fewer than two items are shared.
    """
    if this is None or other is None:
        return None
    a, b = outcomes(this), outcomes(other)
    shared = sorted(set(a) & set(b))
    if len(shared) < 2:
        return None
    d = stats.paired_bootstrap([a[i] for i in shared], [b[i] for i in shared], resamples=RESAMPLES, seed=SEED)
    return {"diff": d.diff, "ci95": [d.low, d.high], "n": d.n}


def effects(folders: dict[tuple, Folder]) -> list[dict]:
    """The four paired differences of EFFECTS, each with the slots it needs that have no folder."""
    rows = []
    for kind, within, this, other in EFFECTS:
        a, b = folders.get((CORE, *this)), folders.get((CORE, *other))
        missing = [slot_name(CORE, *slot) for slot, folder in ((this, a), (other, b)) if folder is None]
        rows.append({"kind": kind, "within": within, "this": this, "other": other, "missing": missing,
                     "paired": paired(a, b)})
    return rows


def timing(folder: Folder | None) -> dict | None:
    """A laptop timing run's n, p50 and p95 of ``latency_s`` (None with no times), model and machine."""
    if folder is None:
        return None
    times = sorted(float(output["latency_s"]) for output in folder.run.outputs.values()
                   if _number(output.get("latency_s")))
    return {"n": len(times),
            "p50": stats.percentile(times, 50) if times else None,
            "p95": stats.percentile(times, 95) if times else None,
            "model": folder.run.config.get("model"),
            "machine": folder.run.env.get("machine") or folder.metrics.get("hardware")}


def decide(folders: dict[tuple, Folder], budget: float) -> dict:
    """E6's pre-registered decision (project log row 153): ``case``, ``quality`` (agent / SFT minus routing / SFT),
    ``decision`` (one sentence) and ``notes`` (each design whose laptop p95 is over the line)."""
    times = {design: timing(folders.get((TIMING, design, None))) for design in DESIGNS}
    agent, routing = folders.get((CORE, *CHALLENGER)), folders.get((CORE, *BASELINE))
    quality = paired(agent, routing)
    agent_time = times["agent"]
    if agent is None or routing is None:
        missing = [slot_name(CORE, *slot) for slot, folder in ((CHALLENGER, agent), (BASELINE, routing))
                   if folder is None]
        case, decision = UNDECIDED, f"It can't be made yet: no run folder for {' or '.join(missing)}."
    elif quality is None:
        case, decision = UNDECIDED, ("It can't be made yet: agent / SFT and routing / SFT share fewer than two "
                                     "scored core_qa items.")
    elif quality["ci95"][0] > 0:
        if agent_time is None or agent_time["p95"] is None:
            why = "is not run" if agent_time is None else "has no latency_s in its outputs.jsonl"
            case, decision = UNDECIDED, ("It can't be made yet: the agent is better on task success (the whole CI "
                                         f"is above 0), so the rule needs the agent's laptop p95, and "
                                         f"{slot_name(TIMING, 'agent')} {why}.")
        elif agent_time["p95"] <= budget:
            case, decision = AGENT, ("Choose the agent design: it is better on task success (the whole CI is above "
                                     f"0) and its laptop p95, {agent_time['p95']:.1f} s, is within the "
                                     f"{budget:g} s line.")
        else:
            case, decision = OVER_LATENCY, ("Keep routing: the agent is better on task success (the whole CI is "
                                            f"above 0), but its laptop p95, {agent_time['p95']:.1f} s, is over the "
                                            f"{budget:g} s line.")
    elif quality["ci95"][1] < 0:
        case, decision = ROUTING_BETTER, "Keep routing: routing is better on task success (the whole CI is below 0)."
    else:
        case, decision = NO_DIFFERENCE, ("Keep routing: no difference shown (the CI includes 0); routing is as good "
                                         "and makes fewer model calls.")
    notes = [f"The {design} design's laptop p95, {t['p95']:.1f} s, is over the {budget:g} s line."
             for design, t in times.items()
             if t and t["p95"] is not None and t["p95"] > budget and not (design == "agent" and case == OVER_LATENCY)]
    return {"case": case, "quality": quality, "decision": decision, "notes": notes, "times": times}


# ------------------------------------------------------------------------------------- the trajectories
def _tools_ok(trace: list[dict]) -> bool:
    return all(line.get("ok") is True for line in trace if line.get("tool"))


def pick_clean(folder: Folder | None) -> str | None:
    """CLEAN_RULE's item, or None when no item fits."""
    if folder is None:
        return None
    for item_id in sorted(folder.run.outputs):
        output = folder.run.outputs[item_id]
        steps = output.get("steps")
        if (output.get("task_success") is True and _number(steps) and steps >= 2
                and _tools_ok(folder.run.traces.get(item_id, []))):
            return item_id
    return None


def pick_wrong(folder: Folder | None) -> tuple[str | None, str]:
    """WRONG_RULE's item and the rule, or WRONG_FALLBACK's when no item ran out of budget."""
    if folder is None:
        return None, WRONG_RULE
    ids = sorted(folder.run.outputs)
    exhausted = [i for i in ids if folder.run.outputs[i].get("budget_exhausted") is True]
    if exhausted:
        return exhausted[0], WRONG_RULE
    failed = [i for i in ids if folder.run.outputs[i].get("task_success") is False]
    return (failed[0] if failed else None), WRONG_FALLBACK


def _eval_items(path: str | None, cache: dict[str, dict]) -> dict[str, dict]:
    """The eval set's items by id, or {} when the file can't be read (the conversation is the fallback)."""
    if not path:
        return {}
    if path not in cache:
        try:
            cache[path] = {item["id"]: item for item in sets.read_items(path)}
        except sets.SetError:
            cache[path] = {}
    return cache[path]


def _conversation_message(run_dir: Path, item_id: str) -> str | None:
    """The user's message in conversations.jsonl (trip line included), or None."""
    path = run_dir / "conversations.jsonl"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("item_id") == item_id:
            users = [m for m in row.get("messages") or [] if isinstance(m, dict) and m.get("role") == "user"]
            return str(users[0].get("content") or "") if users else None
    return None


def _flat(value) -> str:
    """One line with no backticks, so it can sit inside inline code."""
    return " ".join(str(value).split()).replace("`", "'")


def _args(args) -> str:
    if args is None:
        return DASH
    text = _flat(json.dumps(args, ensure_ascii=False, separators=(",", ":")))
    return f"`{text[:ARGS_CHARS - 3] + '...' if len(text) > ARGS_CHARS else text}`"


def trace_line(line: dict) -> str:
    """One trace line as step · agent · tool · args · ok or error · result."""
    status = "ok" if line.get("ok") else f"error: {_flat(line.get('error') or 'not ok')}"
    result = line.get("result")
    shown = f"`{_flat(result)}`" if result not in (None, "") else DASH
    return (f"step {line.get('step')} · {line.get('agent') or 'assistant'} · {line.get('tool') or 'no tool'} · "
            f"{_args(line.get('args'))} · {status} · {shown}")


def _blockquote(text: str) -> list[str]:
    return ["> " + line if line.strip() else ">" for line in text.strip().splitlines()] or [">"]


def _true_false(value) -> str:
    return "true" if value is True else "false" if value is False else DASH


def render_trajectory(title: str, slot: tuple, folder: Folder | None, item_id: str | None, rule: str,
                      cache: dict[str, dict]) -> list[str]:
    """One trajectory section: the rule, the item, its message, the outcome and every trace line."""
    name = slot_name(CORE, *slot)
    if folder is None:
        return [f"### {title} ({name})", "", f"Not picked: {name} was not run.", ""]
    if item_id is None:
        return [f"### {title} ({name})", "", f"No item fits the rule: {rule}.", ""]
    output = folder.run.outputs[item_id]
    item = _eval_items(folder.run.config.get("eval_set_path"), cache).get(item_id)
    if item is not None:
        message, origin, gold = item.get("user_message") or "", "eval set", item.get("gold_triage")
    else:
        message, origin, gold = _conversation_message(folder.run.run_dir, item_id), "conversations.jsonl", None
    out = [f"### {title}: {item_id} ({name})", "", f"Picked by the rule: {rule}.", "",
           f"User message (from the {origin}):" if message is not None else
           "User message: not found in the eval set or conversations.jsonl.", ""]
    if message is not None:
        out += [*_blockquote(message), ""]
    out += [f"- Gold triage: {gold or DASH}",
            f"- System triage: {output.get('triage') or DASH}",
            f"- Task success: {_true_false(output.get('task_success'))}",
            f"- Failure cause: {output.get('failure_cause') or DASH}", "",
            "Trace (step · agent · tool · args · ok or error · result):", ""]
    trace = folder.run.traces.get(item_id, [])
    out += [f"{n}. {trace_line(line)}" for n, line in enumerate(trace, 1)] or ["(no trace lines)"]
    return out + ["", f"Annotation: written by hand in {ANNOTATIONS} (running this report again leaves it alone).", ""]


# ------------------------------------------------------------------------------------- the Markdown
def _entry(entry, fmt: str, with_n: bool = False) -> str:
    """A metric entry as value [low, high], with its n when asked; a dash when the folder doesn't have it."""
    if not isinstance(entry, dict) or not _number(entry.get("value")):
        return DASH
    text = format(entry["value"], fmt)
    ci = entry.get("ci95")
    if isinstance(ci, list) and len(ci) == 2 and all(_number(v) for v in ci):
        text += f" [{format(ci[0], fmt)}, {format(ci[1], fmt)}]"
    if with_n and "n" in entry:
        text += f" (n = {entry['n']})"
    return text


def _rate(value) -> str:
    """A rate that may be a metric entry or a bare share."""
    if _number(value):
        return f"{value:.1%}"
    return _entry(value, ".1%", with_n=True)


def _count(value) -> str:
    if _number(value):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return str(len(value))
    return DASH


def _points(x: float) -> str:
    return f"{round(x * 100, 1) + 0.0:+.1f}"   # + 0.0 turns -0.0 into 0.0


def _diff(entry: dict | None) -> str:
    if entry is None:
        return DASH
    low, high = entry["ci95"]
    return f"{_points(entry['diff'])} [{_points(low)}, {_points(high)}] (n = {entry['n']})"


def _replayed_from(folder: Folder) -> str | None:
    source = folder.run.config.get("replayed_from")
    return Path(str(source)).name if source else None


def _gpu(folder: Folder) -> str | None:
    """The GPU the model's answers came from: a replay's (``e7_replay``, project log row 152) is its source run's."""
    env = folder.run.env
    if _replayed_from(folder) and env.get("source_gpu_name"):
        return env["source_gpu_name"]
    return env.get("gpu_name") or folder.metrics.get("gpu_name")


def _short_gpu(name: str) -> str:
    return re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", name)


def render_table(folders: dict[tuple, Folder]) -> list[str]:
    """Table E6, its notes, and the robustness block of each robustness run."""
    core = [folders[(CORE, *row)] for row in ROWS if (CORE, *row) in folders]
    gpus = sorted({gpu for gpu in map(_gpu, core) if gpu})
    where = f" ({_short_gpu(gpus[0])})" if len(gpus) == 1 else ""
    out = ["## Table E6", "",
           "Each row is one core_qa run. Rates are % with a 95% interval (Wilson), means with a bootstrap "
           "interval. Robustness is the stability of that design and model's robustness run.", "",
           f"| Design / model | Task success | Tool-call acc. | Mean steps | Budget-exhausted "
           f"| p95 latency, s{where} | Robustness |",
           "|---|---|---|---|---|---|---|"]
    for design, model in ROWS:
        folder, robust = folders.get((CORE, design, model)), folders.get((ROBUSTNESS, design, model))
        stability = "not run" if robust is None else _rate(robust.metrics.get("metrics", {}).get("robustness_stability"))
        name = f"{design} / {MODELS[model]}"
        if folder is None:
            out.append(f"| {name} | not run | {DASH} | {DASH} | {DASH} | {DASH} | {stability} |")
            continue
        m = folder.metrics.get("metrics") or {}
        out.append(f"| {name} | {_rate(m.get('task_success'))} | {_rate(m.get('tool_call_accuracy'))} "
                   f"| {_entry(m.get('mean_steps'), '.2f')} | {_rate(m.get('budget_exhaustion_rate'))} "
                   f"| {_entry(m.get('latency_p95_s'), '.1f')} | {stability} |")
    out += ["",
            "Routing's mean steps count model turns only, and its tool-call accuracy counts only the model's own "
            "calls: the calls routing's code makes (trace agent router) are in neither, so a routing run whose model "
            f"called no tool shows {DASH}. Latency is the cluster GPU's, from metrics.json; the laptop's is under "
            "Laptop timing."]
    replays = [f"{design} / {MODELS[model]}" for design, model in ROWS
               if (CORE, design, model) in folders and _replayed_from(folders[(CORE, design, model)])]
    if replays:
        out.append(f"{' and '.join(replays)} {'are replays' if len(replays) > 1 else 'is a replay'} of earlier runs "
                   "(project log row 152): the answers and their GPU time are the source run's, and the latency "
                   "adds the router's time on the laptop's CPU.")
    if len(gpus) > 1:
        out.append(f"The core_qa runs ran on different GPUs ({', '.join(gpus)}), so their latencies can't be "
                   "compared (doc 04 section 9).")
    out += ["", "### Robustness detail", ""]
    robust = [(row, folders[(ROBUSTNESS, *row)]) for row in ROWS if (ROBUSTNESS, *row) in folders]
    if not robust:
        return out + ["No robustness run was given.", ""]
    out += ["A rewrite is stable when its triage matches the clean copy's and its must-include coverage is at most "
            "delta below it (design section 10). Per perturbation, the share of rewrites that were stable.", "",
            "| Design / model | Stability | Typos | Units | Missing country | Clean task success "
            "| Rewrite task success | Clean items | Excluded | Delta |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for (design, model), folder in robust:
        block = folder.metrics.get("robustness") if isinstance(folder.metrics.get("robustness"), dict) else {}
        by = block.get("by_perturbation") if isinstance(block.get("by_perturbation"), dict) else {}
        cells = [_rate((folder.metrics.get("metrics") or {}).get("robustness_stability")),
                 *(_rate(by.get(name)) for name in PERTURBATIONS),
                 _rate(block.get("clean_task_success")), _rate(block.get("rewrite_task_success")),
                 _count(block.get("n_clean")), _count(block.get("excluded")), _count(block.get("delta"))]
        out.append(f"| {design} / {MODELS[model]} | " + " | ".join(cells) + " |")
    return out + [""]


def _listed(noun: str, values: list[float]) -> str:
    points = " and ".join(_points(v) for v in values)
    return f"the {noun}{'s' if len(values) > 1 else ''} ({points} points)"


def compare_effects(rows: list[dict]) -> str:
    """One sentence on the size of the design effects against the model effects."""
    design = [r["paired"]["diff"] for r in rows if r["kind"] == "design" and r["paired"]]
    model = [r["paired"]["diff"] for r in rows if r["kind"] == "model" and r["paired"]]
    if not design or not model:
        return "The design and model effects can't be compared until at least one of each is measured."
    d_text, m_text = _listed("design effect", design), _listed("model effect", model)
    d_size, m_size = [abs(round(v * 100, 1)) for v in design], [abs(round(v * 100, 1)) for v in model]
    verb = "are" if len(design) > 1 else "is"
    if max(d_size) < min(m_size):
        return f"In size, {d_text} {verb} smaller than {m_text}."
    if max(m_size) < min(d_size):
        return f"In size, {d_text} {verb} larger than {m_text}."
    return f"In size, neither kind is larger every time: {d_text}, {m_text}."


def render_effects(rows: list[dict]) -> list[str]:
    out = ["## Harness vs model", "",
           "Task success per item (1 or 0, from outputs.jsonl), paired on the core_qa items both runs answered; "
           f"difference in percentage points with a paired bootstrap 95% interval ({RESAMPLES} resamples, seed {SEED}).",
           "",
           "| Effect | Held fixed | Difference | Points [95% CI] (n) |",
           "|---|---|---|---|"]
    for r in rows:
        what = ("routing - agent" if r["kind"] == "design" else "SFT - base")
        cell = f"not run ({' and '.join(r['missing'])})" if r["missing"] else _diff(r["paired"])
        out.append(f"| {r['kind'].capitalize()} | {r['within']} | {what} | {cell} |")
    return out + ["", compare_effects(rows), ""]


def render_timing(times: dict[str, dict | None], budget: float) -> list[str]:
    out = ["## Laptop timing", "",
           f"End-to-end latency_s per answer on the laptop's CPU, from outputs.jsonl; the budget is a p95 of at most "
           f"{budget:g} s (budgets.latency_p95_s).", "",
           f"| Design | Model | n | p50 latency, s | p95 latency, s | Within {budget:g} s | Machine |",
           "|---|---|---|---|---|---|---|"]
    for design in DESIGNS:
        t = times.get(design)
        if t is None:
            out.append(f"| {design} | not run | {DASH} | {DASH} | {DASH} | {DASH} | {DASH} |")
            continue
        p50, p95 = (DASH if t[k] is None else f"{t[k]:.1f}" for k in ("p50", "p95"))
        within = DASH if t["p95"] is None else ("yes" if t["p95"] <= budget else "no")
        out.append(f"| {design} | {t['model'] or DASH} | {t['n']} | {p50} | {p95} | {within} | {t['machine'] or DASH} |")
    return out + [""]


def render_decision(result: dict, budget: float) -> list[str]:
    out = ["## Decision (pre-registered, project log row 153)", "",
           "Baseline: routing / SFT. The agent design is chosen if and only if the paired 95% CI of task success "
           "(agent / SFT - routing / SFT, on core_qa) lies entirely above 0 and the agent's laptop p95 is at most "
           f"{budget:g} s (budgets.latency_p95_s in the eval config). Otherwise routing is kept.", "",
           f"- Task success, agent / SFT - routing / SFT: {_diff(result['quality'])}"]
    for design in DESIGNS:
        t = result["times"].get(design)
        shown = "not run" if t is None else DASH if t["p95"] is None else f"{t['p95']:.1f} s"
        out.append(f"- Laptop p95, {design}: {shown}")
    out += ["", f"**Decision:** {result['decision']}"]
    if result["notes"]:
        out += ["", *result["notes"]]
    return out + [""]


def render_folders(folders: dict[tuple, Folder]) -> list[str]:
    order = ([(CORE, *row) for row in ROWS] + [(ROBUSTNESS, *row) for row in ROWS]
             + [(TIMING, design, None) for design in DESIGNS])
    out = ["## Run folders used", "", "| Slot | Folder | GPU | Machine |", "|---|---|---|---|"]
    for slot in order:
        folder = folders.get(slot)
        if folder is not None:
            machine = folder.run.env.get("machine") or folder.metrics.get("hardware")
            if _replayed_from(folder):
                machine = f"{machine or DASH}, replaying {_replayed_from(folder)}"
            out.append(f"| {slot_name(*slot)} | {folder.run.run_dir.name} | {_gpu(folder) or DASH} "
                       f"| {machine or DASH} |")
    return out + [""]


def render(folders: dict[tuple, Folder], budget: float) -> str:
    """The whole report."""
    cache: dict[str, dict] = {}
    clean_folder, wrong_folder = folders.get((CORE, "agent", "sft")), folders.get((CORE, "agent", "base"))
    wrong_id, wrong_rule = pick_wrong(wrong_folder)
    out = ["# E6: agent vs routing, and harness vs model", "",
           "Both designs ran with the same pre-router (rules + classifier) and no critic. The SFT model is Qwen3-1.7B "
           "with the LoRA adapter; the base model is Qwen3-1.7B with no adapter and a few-shot prompt.", ""]
    out += render_table(folders)
    out += render_effects(effects(folders))
    result = decide(folders, budget)
    out += render_timing(result["times"], budget)
    out += render_decision(result, budget)
    out += ["## Trajectories for hand annotation", "",
            "Picked by rules fixed before reading them, one clean and one that went wrong.", ""]
    out += render_trajectory("Clean", ("agent", "sft"), clean_folder, pick_clean(clean_folder), CLEAN_RULE, cache)
    out += render_trajectory("Went wrong", ("agent", "base"), wrong_folder, wrong_id, wrong_rule, cache)
    out += render_folders(folders)
    return "\n".join(out).rstrip("\n") + "\n"


def latency_budget(eval_config, path: Path) -> float:
    """``budgets.latency_p95_s`` from the eval config."""
    budgets = eval_config.get("budgets") if isinstance(eval_config, dict) else None
    value = budgets.get("latency_p95_s") if isinstance(budgets, dict) else None
    if not _number(value):
        raise ScoreError(f"{path} has no budgets.latency_p95_s, which the decision needs")
    return float(value)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report and write it; returns 0, or 2 with one sentence on stderr when a folder can't be used."""
    parser = argparse.ArgumentParser(prog="python -m ota.eval.e6_report",
                                     description="E6's table, harness-vs-model differences, laptop timing, decision "
                                                 "and trajectories.")
    parser.add_argument("runs", type=Path, nargs="+", metavar="DIR", help="E6 run folders")
    parser.add_argument("--eval-config", type=Path, default=DEFAULT_CONFIG,
                        help=f"the latency budget (default {DEFAULT_CONFIG.as_posix()})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"where to write the Markdown (default {DEFAULT_OUT.as_posix()})")
    args = parser.parse_args(argv)
    try:
        eval_config = yaml.safe_load(args.eval_config.read_text(encoding="utf-8")) or {}
        budget = latency_budget(eval_config, args.eval_config)
        text = render(read_folders(args.runs), budget)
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
