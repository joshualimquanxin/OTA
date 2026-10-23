"""Draft labelled messages for the triage classifier (owner: M; task F2 in the team plan).

The safety check in front of the assistant sorts every message into EMERGENCY,
URGENT, ROUTINE or NON_MEDICAL (docs/INTERFACES.md), and its classifier learns
from about 120 messages per label. The teacher drafts them; the Safety & testing
teammate then corrects the labels in the shared sheet's "triage" tab. It runs on
the laptop, because it needs the internet:

    python -m ota.training.draft_triage --config configs/triage_drafts.yaml

The plan is fixed before the teacher is asked: each hazard gets the same number of
messages per label, spread over the countries and writing styles, and some are
written close to the line with a neighbouring label, because those are the ones
the classifier finds hard. The teacher writes one message per slot of the plan.

The CSV has one row per message. ``draft_label`` is the label the message was
written for; ``label`` starts as the same and is the column the teammate changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ota import settings
from ota.training.dedupe import Seen
from ota.training.teacher import DEFAULT_MODEL, Teacher, TeacherBadReply, TeacherError, plain

LABELS = ("EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL")
# The labels a borderline message can sit close to.
NEIGHBOURS = {"EMERGENCY": ("URGENT",), "URGENT": ("EMERGENCY", "ROUTINE"),
              "ROUTINE": ("URGENT", "NON_MEDICAL"), "NON_MEDICAL": ("ROUTINE",)}
COLUMNS = ["id", "message", "draft_label", "label", "hazard", "country", "style", "borderline_with", "note"]
MAX_WORDS = 80

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "per_label_per_hazard": 10,
    "batch_size": 20,
    "borderline_share": 0.3,
    "no_country_share": 0.25,
    "hazards": ["heat illness", "dehydration", "hypothermia", "altitude illness", "lightning", "snakebite",
                "stings and allergic reactions", "bleeding wounds", "sprains and suspected fractures", "head injury",
                "getting lost or running out of daylight", "water treatment"],
    "countries": {"MY": "Malaysia", "NP": "Nepal", "JP": "Japan"},
    "styles": ["calm and clear"],
    "teacher": {"model": DEFAULT_MODEL, "reasoning_effort": "medium", "temperature": 1.0,
                "max_completion_tokens": 8192},
    "out": "data/triage/triage_drafts.csv",
    "cache": "data/teacher_cache",
}

SYSTEM = """\
You write realistic messages that people on treks, hikes and camping trips might type into an \
offline first-aid and safety assistant. The messages will train a classifier that sorts each one \
into one of four triage labels:

- EMERGENCY: a life is in danger now; they need to call for help now. Example: "He's not breathing and his lips are blue."
- URGENT: needs medical care today, or an evacuation, but no one is dying this minute. Example: "Snake bit my ankle 10 minutes ago."
- ROUTINE: a health question with no rush. Example: "How do I look after a blister on day 2?"
- NON_MEDICAL: gear, planning or navigation, with no one hurt or ill. Example: "How much water should 4 of us carry for a 6-hour hike?"

You get a hazard and a list of slots. Write one message for each slot: about the hazard, fitting \
the slot's label under the definitions above, in the slot's style.

- Write as the person typing, about themselves or someone with them.
- Keep every message about the hazard. A NON_MEDICAL one asks about gear, planning or rules for it.
- Usually one to three sentences, never more than 60 words.
- Make the details the label depends on clear (how bad, for how long, how far from help), but \
don't name the label.
- Use only details a hiker could see or feel; no measurements like blood pressure.
- If the slot gives a country, set the message there, with a place or detail from that country. \
If the country is null, name no place, region or country at all.
- A slot with borderline_with sits close to the line with that label, but under the definitions \
it still belongs to its own label.
- Vary the people, ages, places, times and wording; no two messages should read alike.
- Use no real person's name.

Reply with JSON: {"messages": [{"slot": <slot number>, "text": "<the message>"}]}, one entry per slot."""

SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {
        "type": "object",
        "properties": {"slot": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["slot", "text"], "additionalProperties": False}}},
    "required": ["messages"], "additionalProperties": False,
}


class ConfigError(ValueError):
    """A config that can't be used, with what's wrong in plain words."""


@dataclass(frozen=True)
class Slot:
    """One message to ask the teacher for."""
    hazard: str
    label: str
    country: str | None  # a country's name, or None for a message that doesn't say where
    style: str
    borderline_with: str | None  # the neighbouring label it sits close to, if it's a borderline one


# --------------------------------------------------------------------- the config
def load_config(path: str | Path) -> dict:
    """Read and check a triage-drafts config. Raises ConfigError saying what's wrong."""
    path = Path(path)

    def fail(message: str):
        raise ConfigError(f"{path}: {message}")

    config = settings.merge(DEFAULTS, settings.read(path, ConfigError), fail, plain=("countries",))
    if not settings.whole(config["seed"], 0):
        fail("seed must be a whole number")
    for name in ("per_label_per_hazard", "batch_size"):
        if not settings.whole(config[name], 1):
            fail(f"{name} must be a whole number of 1 or more")
    for name in ("borderline_share", "no_country_share"):
        if not settings.share(config[name]):
            fail(f"{name} must be a share between 0 and 1, e.g. 0.3")
    for name in ("hazards", "styles"):
        items = config[name]
        if not isinstance(items, list) or not items or not all(isinstance(i, str) and i.strip() for i in items):
            fail(f"{name} must be a list with at least one entry, one per line starting with '- '")
        if len(set(items)) != len(items):
            fail(f"{name} lists the same entry twice")
    countries = config["countries"]
    if not isinstance(countries, dict) or not countries or not all(
            isinstance(code, str) and isinstance(name, str) and name.strip() for code, name in countries.items()):
        fail("countries must be codes and names, e.g. countries: {MY: Malaysia, NP: Nepal}")
    teacher = config["teacher"]
    if teacher["reasoning_effort"] not in ("low", "medium", "high"):
        fail("teacher.reasoning_effort must be low, medium or high")
    if not settings.whole(teacher["max_completion_tokens"], 256):
        fail("teacher.max_completion_tokens must be a whole number of 256 or more")
    for name in ("out", "cache"):
        if not isinstance(config[name], str) or not config[name]:
            fail(f"{name} must be a file or folder path")
    return config


# --------------------------------------------------------------------- the plan
def plan_slots(config: dict) -> list[Slot]:
    """Every message to ask for, the same each time for the same config. Each hazard gets
    per_label_per_hazard messages per label; within each hazard and label, the borderline
    and no-country shares are exact, the countries take turns, and the styles take turns
    across the hazard. A hazard's slots are shuffled so each request mixes the labels."""
    countries, styles = list(config["countries"].values()), config["styles"]
    count = config["per_label_per_hazard"]
    borderline = int(config["borderline_share"] * count + 0.5)
    no_country = int(config["no_country_share"] * count + 0.5)
    slots = []
    for hazard in config["hazards"]:
        rng = random.Random(f"{config['seed']}|{hazard}")
        plan = []
        for label in LABELS:
            start = rng.randrange(len(countries))
            places = [None] * no_country + [countries[(start + i) % len(countries)] for i in range(count - no_country)]
            near = [rng.choice(NEIGHBOURS[label]) for _ in range(borderline)] + [None] * (count - borderline)
            rng.shuffle(places)
            rng.shuffle(near)
            plan += [(label, place, neighbour) for place, neighbour in zip(places, near)]
        rng.shuffle(plan)
        offset = rng.randrange(len(styles))
        slots += [Slot(hazard, label, place, styles[(offset + i) % len(styles)], neighbour)
                  for i, (label, place, neighbour) in enumerate(plan)]
    return slots


# --------------------------------------------------------------------- asking the teacher
def _request_text(hazard: str, batch: list[Slot]) -> str:
    slots = [{"slot": number, "label": slot.label, "country": slot.country, "style": slot.style,
              "borderline_with": slot.borderline_with} for number, slot in enumerate(batch, 1)]
    return (f"Hazard: {hazard}\n\nWrite one message for each of these {len(batch)} slots.\n\n"
            + json.dumps(slots, indent=1, ensure_ascii=False))


def _usable(reply: Any, size: int) -> dict[int, str]:
    """The messages in a reply, by slot number, leaving out any that are empty, too long,
    for a slot that doesn't exist, or a second answer for the same slot."""
    texts: dict[int, str] = {}
    for item in reply.get("messages", []) if isinstance(reply, dict) else []:
        number, text = item.get("slot"), plain(item.get("text") or "")
        if isinstance(number, int) and 1 <= number <= size and number not in texts and text \
                and len(text.split()) <= MAX_WORDS:
            texts[number] = text
    return texts


def _ask(teacher: Teacher, question: str, size: int, seed: int) -> dict[int, str]:
    try:
        return _usable(teacher.ask_json(SYSTEM, question, SCHEMA, name="triage_messages", seed=seed), size)
    except TeacherBadReply:
        return {}  # nothing usable came back: every slot counts as missing


def _write_batch(teacher: Teacher, config: dict, hazard: str, batch: list[Slot]) -> dict[int, str]:
    """The teacher's messages for one request, asked a second time if slots are missing.
    Slots still missing after that are left out; running the command again retries them."""
    question = _request_text(hazard, batch)
    texts = _ask(teacher, question, len(batch), config["seed"])
    if len(texts) < len(batch):
        again = _ask(teacher, question, len(batch), config["seed"] + 1)
        texts.update({number: text for number, text in again.items() if number not in texts})
    return texts


def draft(config: dict, teacher: Teacher, progress: Callable[[str], None] | None = None) -> tuple[list[dict], dict]:
    """Ask the teacher for every slot of the plan. Returns the CSV rows and a count of the
    slots it didn't fill and of the near-duplicate messages left out."""
    slots, size = plan_slots(config), config["batch_size"]
    kept: list[tuple[Slot, str]] = []
    seen = Seen()
    missing = duplicates = 0
    for hazard in config["hazards"]:
        group = [slot for slot in slots if slot.hazard == hazard]
        written = 0
        for start in range(0, len(group), size):
            batch = group[start:start + size]
            texts = _write_batch(teacher, config, hazard, batch)
            missing += len(batch) - len(texts)
            for number, slot in enumerate(batch, 1):
                if number not in texts:
                    continue
                if seen.repeats(texts[number]):
                    duplicates += 1
                    continue
                kept.append((slot, texts[number]))
                written += 1
        if progress:
            progress(f"  {hazard}: {written} messages")

    rows = [{"id": f"triage-{number:04d}", "message": text, "draft_label": slot.label, "label": slot.label,
             "hazard": slot.hazard, "country": slot.country or "", "style": slot.style,
             "borderline_with": slot.borderline_with or "", "note": ""}
            for number, (slot, text) in enumerate(kept, 1)]
    return rows, {"written": len(rows), "missing": missing, "duplicates": duplicates}


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------- the command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draft labelled messages for the triage classifier (task F2).")
    parser.add_argument("--config", default="configs/triage_drafts.yaml", help="a YAML file in configs/")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as err:
        print(f"Can't draft: {err}", file=sys.stderr)
        return 2

    hazards, count = config["hazards"], config["per_label_per_hazard"]
    total = len(hazards) * len(LABELS) * count
    per_hazard = len(LABELS) * count
    requests = len(hazards) * -(-per_hazard // config["batch_size"])
    print(f"Drafting {total} triage messages: {len(hazards)} hazards x {len(LABELS)} labels x {count}, "
          f"in {requests} requests to the teacher.", flush=True)
    teacher = Teacher(config["cache"], **config["teacher"])
    try:
        rows, report = draft(config, teacher, progress=lambda line: print(line, flush=True))
    except TeacherError as err:
        print(f"Stopped: {err}", file=sys.stderr)
        print(teacher.summary())
        return 1

    write_csv(config["out"], rows)
    by_label = ", ".join(f"{label} {sum(row['draft_label'] == label for row in rows)}" for label in LABELS)
    print(f"Wrote {len(rows)} messages to {Path(config['out']).as_posix()}")
    print(f"  {by_label}")
    print(f"  {report['duplicates']} near-duplicates left out; {report['missing']} slots the teacher didn't fill")
    if report["missing"]:
        print("  To retry those, run the same command again: finished requests come from saved replies.")
    print(teacher.summary())
    print("Next: import the file into the shared sheet's \"triage\" tab (File > Import > Upload > Replace current "
          "sheet). The teammate changes the label column where it's wrong and writes why in note.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
