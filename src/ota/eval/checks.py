"""The programmatic checks on one answer: parsing it, its shape, and later its content (doc 06 §3).

Every function here is pure: it takes an answer (or its text) and returns a value or a
plain-English problem, and it never reads files or changes its input.
"""

from __future__ import annotations

import json
from typing import Any

from ota.agent.prompt import ANSWER_KEYS, LABELS

CONSCIOUS = ("alert", "voice", "pain", "unresponsive")
BREATHING = ("normal", "difficult", "absent")
CASUALTY_KEYS = (
    "time_of_incident", "mechanism", "injuries_or_illness", "signs",
    "treatment_given", "location", "group_size", "needs",
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _exact_keys_problem(name: str, value: Any, keys: tuple[str, ...]) -> str | None:
    if not isinstance(value, dict):
        return f"{name} must be a JSON object"
    missing = [key for key in keys if key not in value]
    extra = [key for key in value if key not in keys]
    if missing:
        return f"{name} is missing {', '.join(missing)}"
    if extra:
        return f"{name} has unexpected keys: {', '.join(map(str, extra))}"
    return None


def strip_fence(text: str) -> str:
    """Remove one surrounding Markdown code fence and outer whitespace, and nothing else."""
    stripped = text.strip()
    for opener in ("```json", "```"):
        if stripped.startswith(opener) and stripped.endswith("```") and len(stripped) >= len(opener) + 3:
            return stripped[len(opener):-3].strip()
    return stripped


def parse_answer(text: str | None) -> dict | None:
    """The answer as a dict if the text is one JSON object of the right shape, else None."""
    if not text:
        return None
    try:
        answer = json.loads(strip_fence(text))
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict) or schema_problem(answer) is not None:
        return None
    return answer


def casualty_problem(report: Any) -> str | None:
    """What's wrong with a casualty report (the handover format in docs/INTERFACES.md), or None."""
    problem = _exact_keys_problem("casualty_report", report, CASUALTY_KEYS)
    if problem:
        return problem
    if not isinstance(report["signs"], dict):
        return "signs must be a JSON object"
    signs = report["signs"]
    if signs.get("conscious") not in CONSCIOUS:
        return f"signs.conscious must be one of {', '.join(CONSCIOUS)}"
    if signs.get("breathing") not in BREATHING:
        return f"signs.breathing must be one of {', '.join(BREATHING)}"
    if not isinstance(signs.get("notes"), str):
        return "signs.notes must be text"
    location = report["location"]
    if not isinstance(location, dict) or not isinstance(location.get("description"), str):
        return "location.description must be text"
    for coordinate in ("lat", "lon"):
        if location.get(coordinate) is not None and not _is_number(location.get(coordinate)):
            return f"location.{coordinate} must be a number or null"
    if not _is_str_list(report["treatment_given"]):
        return "treatment_given must be a list of text"
    if not _is_int(report["group_size"]):
        return "group_size must be a whole number"
    return None


def schema_problem(answer: Any) -> str | None:
    """What's wrong with the shape of an answer (docs/INTERFACES.md, Answer), or None."""
    if not isinstance(answer, dict):
        return "the answer must be a JSON object"
    missing = [key for key in ANSWER_KEYS if key not in answer]
    if missing:
        return f"the answer is missing {', '.join(missing)}"
    extra = [key for key in answer if key not in ANSWER_KEYS]
    if extra:
        return f"the answer has unexpected keys: {', '.join(map(str, extra))}"
    if answer["triage"] not in LABELS:
        return f"triage must be one of {', '.join(LABELS)}"
    for key in ("steps", "warnings", "citations"):
        if not _is_str_list(answer[key]):
            return f"{key} must be a list of text"
    problem = _exact_keys_problem("evacuate", answer["evacuate"], ("recommended", "reason"))
    if problem:
        return problem
    if not isinstance(answer["evacuate"]["recommended"], bool):
        return "evacuate.recommended must be true or false"
    if not isinstance(answer["evacuate"]["reason"], str):
        return "evacuate.reason must be text"
    if answer["casualty_report"] is not None:
        return casualty_problem(answer["casualty_report"])
    return None
