"""Which emergency card fits a message, so the pop-up can open it first (project log row 130, owner: Joshua).

A short, explicit list of phrases per card, read by people, not guessed by the model: a message that
matches none opens no card, and the pop-up stays as it was. The app also runs it on the section names an
answer cites ("Dehydration: Introduction"), so a misspelt message ("dyhrdrated") still finds its card
through the search; the phrases cover IFRC's section names. Spelling-tolerant matching was tried and left
out: "hydrated" scores close to "dehydrated", "lighting" to "lightning" and "breeding" to "bleeding".
Phrases match whole words in any case; a pattern ending in a word stem (``dehydrat``) takes any ending. Plain ``re``, so the phone can run it.
The keys are the card titles in ``ota.guardrails.cards`` (tests/test_app.py checks they stay so).
"""

from __future__ import annotations

import re
from functools import lru_cache

PATTERNS: dict[str, list[str]] = {
    "Not Breathing (CPR)": [
        r"(not|isn'?t|is not|stopped|no longer|isnt|aren'?t)\s+breathing", r"cpr", r"chest\s+compressions?",
        r"no\s+pulse", r"unresponsive", r"collaps\w*", r"gasping", r"cardiac\s+arrest", r"drown\w*",
    ],
    "Heat Illness (Heat Stroke)": [
        r"heat\s*stroke", r"heat\s+(exhaustion|illness|cramps?)", r"overheat\w*", r"stopped\s+sweating",
        r"hypertherm\w*",  # IFRC 2025's section name for heat stroke
    ],
    "Dehydration": [r"dehydrat\w*", r"dark\s+(urine|pee)", r"not\s+(peeing|urinating)"],
    "Hypothermia": [r"hypotherm\w*", r"shiver\w*", r"freezing"],
    "Lightning Strike": [r"lightning", r"struck\s+by", r"thunder\w*"],
    "Stings and Severe Allergic Reaction (Anaphylaxis)": [
        r"stung", r"stings?", r"(bee|wasp|hornet|jellyfish)s?", r"anaphyla\w*", r"allerg\w*",
        r"throat\s+(is\s+)?(swelling|closing)", r"epi\s*-?pen",
    ],
    "Severe Bleeding": [r"bleed\w*", r"deep\s+cut", r"gash\w*", r"wound\w*", r"tourniquet"],
    "Sprains and Suspected Fractures": [
        r"sprain\w*", r"fractur\w*", r"broken\s+(arm|leg|ankle|wrist|bone|foot|hand)", r"twist(ed)?\s+(\w+\s+)?ankle",
        r"dislocat\w*",
    ],
    "Head Injury": [
        r"head\s+injur\w*", r"(hit|banged|bumped)\s+(his|her|my|their|your)\s+head", r"concuss\w*",
        r"knocked\s+(out|unconscious)", r"skull", r"spinal\s+injur\w*",
    ],
}


@lru_cache(maxsize=1)
def _compiled() -> dict[str, re.Pattern]:
    return {title: re.compile(r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)", re.I)
            for title, patterns in PATTERNS.items()}


def matching(text: str) -> list[str]:
    """The titles of the cards whose phrases are in ``text``, in the cards' order."""
    text = text.replace("’", "'")
    return [title for title, pattern in _compiled().items() if pattern.search(text)]


def merged(earlier: list[str], new: list[str]) -> list[str]:
    """Earlier titles first, then new ones not already there."""
    return [*earlier, *(title for title in new if title not in earlier)]
