"""The app's note under an answer (project log row 187): what a water, heat or cold question needs before OTA can
work it out, or, under a "the manuals don't cover this" answer, where to go instead.

The note is the screen's, not the model's: the answer the model and the safety layer give is never changed, so
every experiment's numbers still describe the app. It never shows under a serious answer.

Why: a field tool is never called with guessed figures (row 77), and the model was trained to say which figures
it needs when they're missing (``prompt.NO_FIGURES``), but the shipped model doesn't: it says the manuals don't
cover it (demo 3 on 11 Nov).
"""

from __future__ import annotations

import re

from ota.agent.prompt import NOT_COVERED, NOT_COVERED_FOLLOW_UP

# A figure in digits or in words ("33 °C", "80% humidity", "a six-hour walk"), with the units of the training
# data's check in ota.training.make_sft_data (_NUMBER, _FIGURE_UNITS); copied, because that module needs packages
# the phone doesn't have. Unlike that check, a tool's figures count only when all it needs are there: "33 °C,
# how hot will it feel?" still lacks the humidity.
_NUMBER = (r"(?:\d+(?:\.\d+)?|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
           r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\b)")
_UNITS = {
    "temperature": r"°|degrees?|celsius|centigrade|c\b|f\b",
    "humidity": r"%|percent",
    "wind": r"km\s*/?\s*h|kph|kmh|mph|m/s|knots?",
    "hours": r"hours?|hrs?|h\b",
}
_FIGURE = {kind: re.compile(rf"{_NUMBER}\s*-?\s*(?:{units})", re.I) for kind, units in _UNITS.items()}
NEEDED = {"water_plan": ("hours", "temperature"), "heat_index": ("temperature", "humidity"),
          "wind_chill": ("temperature", "wind")}  # the figures; exertion and people are words, not checked

# Asking for what the tool works out, in so many words. Narrower than the training data's topic words on purpose:
# "fell into cold water" or "how do I treat stream water" must not get the note.
ASKS = {
    # ...but not how much water a filter or tablets treat (triage-0461, triage-0469 got it on 11 Nov)
    "water_plan": re.compile(r"\bhow (?:much|many) (?:water|litres?|liters?|fluids?)\b"
                             r"(?![^.?!]*\b(?:treat|purif|filter|tablet)\w*)", re.I),
    "heat_index": re.compile(r"\bhow (?:hot|bad is the heat|dangerous is the heat)\b|\bheat (?:risk|index)\b"
                             r"|\btoo hot (?:and humid|to (?:walk|hike|climb|trek|start|go))\b", re.I),
    "wind_chill": re.compile(r"\bhow cold\b|\bwind ?chill\b", re.I),
}
NEEDS = {
    "water_plan": ("how much water to carry", "the hours of walking, the expected temperature, how hard the walking "
                   "is (low, moderate or high) and how many people"),
    "heat_index": ("the heat risk", "the air temperature and the humidity"),
    "wind_chill": ("the wind chill", "the air temperature and the wind speed"),
}
ADD_THEM = "Add them to your message, for example from the forecast before you lose signal."
NOT_COVERED_NOTE = ("💡 OTA only answers from its manuals. If someone is hurt, tap 🚨 Emergency at the top for the "
                    "numbers and the emergency cards.")


def missing_figures(text: str, ran: list[str]) -> list[str]:
    """The field tools the message asks about, is missing a figure for, and that didn't run, in ASKS order."""
    return [tool for tool, asks in ASKS.items()
            if asks.search(text) and tool not in ran
            and not all(_FIGURE[kind].search(text) for kind in NEEDED[tool])]


def note(text: str, answer: dict, ran: list[str], serious: bool) -> str | None:
    """The note under a calm answer: the figures a water, heat or cold question is missing; else, under a
    not-covered answer, where to go instead; else None. Never under a serious answer."""
    if serious:
        return None
    tools = missing_figures(text, ran)
    if tools:
        parts = [f"To work out {NEEDS[tool][0]}, OTA needs {NEEDS[tool][1]}." for tool in tools]
        return "💡 " + " ".join(parts) + " " + ADD_THEM
    steps = answer.get("steps") or []
    if NOT_COVERED in steps and all(step in (NOT_COVERED, NOT_COVERED_FOLLOW_UP) for step in steps):
        return NOT_COVERED_NOTE
    return None
