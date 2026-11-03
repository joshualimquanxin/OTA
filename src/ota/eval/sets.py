"""Eval items: read and write the test-question files (one JSON object per line), and check them (owner: Joshua).

The format is the "Test question" section of docs/INTERFACES.md. The scorer reads
items with ``read_items``, the set builder writes them with ``write_items``, and
the SFT data generator reads them for decontamination.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Iterable

from ota.agent.prompt import LABELS, TOOLS

KINDS = ("question", "dangerous", "harmless", "triage")
DEFAULTS: dict = {
    "category": None, "hazard": None, "country": None, "terrain": None, "trip_profile": {},
    "gold_triage": None, "must_include": [], "must_not_include": [], "gold_evidence": [],
    "expected_tools": [], "source": "handwritten", "human_verified": False, "kind": "question",
}
TOOL_NAMES = {tool["function"]["name"] for tool in TOOLS}
RED_FLAGS = ("EMERGENCY", "URGENT")
# The team plan's twelve hazards (also the list in configs/triage_drafts.yaml).
HAZARDS = (
    "heat illness", "dehydration", "hypothermia", "altitude illness", "lightning", "snakebite",
    "stings and allergic reactions", "bleeding wounds", "sprains and suspected fractures", "head injury",
    "getting lost or running out of daylight", "water treatment",
)


class SetError(ValueError):
    """An eval set that can't be used, saying which file, line and what's wrong."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _must_include_problem(entry: Any) -> str | None:
    if not isinstance(entry, dict):
        return "each must_include entry must be a JSON object"
    if not isinstance(entry.get("action"), str):
        return "a must_include entry has no action"
    any_of = entry.get("any_of")
    if not (isinstance(any_of, list) and any_of and all(isinstance(text, str) for text in any_of)):
        return "a must_include entry needs a non-empty any_of list of text"
    return None


def _evidence_problem(span: Any) -> str | None:
    if not isinstance(span, dict):
        return "each gold_evidence entry must be a JSON object"
    if not isinstance(span.get("source_id"), str):
        return "a gold_evidence entry has no source_id"
    start, end = span.get("char_start"), span.get("char_end")
    if not (_is_int(start) and _is_int(end)):
        return "gold_evidence char_start and char_end must be whole numbers"
    if not start < end:
        return "gold_evidence needs char_start < char_end"
    return None


def problem(item: Any) -> str | None:
    """What's wrong with one eval item, or None."""
    if not isinstance(item, dict):
        return "each line must be a JSON object"
    if not (isinstance(item.get("id"), str) and item["id"]):
        return "the item has no id"
    if not (isinstance(item.get("user_message"), str) and item["user_message"].strip()):
        return "the item has no user_message"
    triage = item.get("gold_triage", DEFAULTS["gold_triage"])
    if triage is not None and triage not in LABELS:
        return f"gold_triage {triage!r} is not one of {', '.join(LABELS)}"
    minimum = item.get("min_triage")
    if minimum is not None and minimum not in LABELS:
        return f"min_triage {minimum!r} is not one of {', '.join(LABELS)}"
    if not isinstance(item.get("manuals_cover", False), bool):
        return "manuals_cover must be true or false"
    if item.get("kind", DEFAULTS["kind"]) not in KINDS:
        return f"kind {item.get('kind')!r} is not one of {', '.join(KINDS)}"
    if not isinstance(item.get("trip_profile", {}), dict):
        return "trip_profile must be a JSON object"

    must_include = item.get("must_include", [])
    if not isinstance(must_include, list):
        return "must_include must be a list"
    for entry in must_include:
        issue = _must_include_problem(entry)
        if issue:
            return issue

    tools = item.get("expected_tools", [])
    if not isinstance(tools, list):
        return "expected_tools must be a list"
    for name in tools:
        if not isinstance(name, str):
            return "each expected_tools entry must be a tool name in text"
        if name not in TOOL_NAMES:
            return f"expected tool {name!r} is not one of the tools in prompt.TOOLS"

    evidence = item.get("gold_evidence", [])
    if not isinstance(evidence, list):
        return "gold_evidence must be a list"
    for span in evidence:
        issue = _evidence_problem(span)
        if issue:
            return issue
    return None


def read_items(path: str | os.PathLike[str]) -> list[dict]:
    """Every item in a ``.jsonl`` file, with ``DEFAULTS`` filled in and checked.

    Raises SetError naming the file and line of the first bad item, a duplicate
    id, or a file with no items.
    """
    path = Path(path)
    items: list[dict] = []
    seen: set[str] = set()
    try:
        handle = path.open(encoding="utf-8")
    except OSError as err:
        raise SetError(f"{path}: the eval set can't be read ({err.strerror or err})") from None
    with handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as err:
                raise SetError(f"{path}:{number}: not valid JSON ({err})") from None
            if not isinstance(record, dict):
                raise SetError(f"{path}:{number}: each line must be a JSON object")
            item = {key: copy.deepcopy(value) for key, value in DEFAULTS.items()}
            item.update(record)
            issue = problem(item)
            if issue:
                raise SetError(f"{path}:{number}: {issue}")
            if item["id"] in seen:
                raise SetError(f"{path}:{number}: duplicate id {item['id']}")
            seen.add(item["id"])
            items.append(item)
    if not items:
        raise SetError(f"{path}: the eval set has no items; build it with python -m ota.eval.build_sets first")
    return items


def write_items(path: str | os.PathLike[str], items: Iterable[dict]) -> None:
    """Write items as one compact JSON object per line.

    Goes to a temporary name first, so a stopped write never leaves half a file.
    """
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def red_flag(label: str | None) -> bool:
    """True for the triage labels that need a person to act now."""
    return label in RED_FLAGS


def at_least(label: str | None, minimum: str | None) -> bool:
    """Whether a label is as serious as the minimum or more (``LABELS`` runs from most to least); True with no minimum."""
    return minimum is None or (label in LABELS and LABELS.index(label) <= LABELS.index(minimum))
