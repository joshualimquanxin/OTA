"""Which country's emergency numbers a person gets: only one they gave (project log row 88).

Models trained on the same data guess a country when they aren't told one, and a guessed country
is a wrong number stated as fact. So the code decides: a code the model asks for counts only when
the trip form or the person's message names that country. A guess gives way to what they did
give, and with nothing to go on there is no number, so the model says to call the local one.
"""

from __future__ import annotations

import re

from ota.agent import prompt

# The trip form's places (tests/test_country.py keeps them covered), the countries, and the names
# people use for where they are. "Japanese" is here for the Japanese Alps.
NAMES = {
    "MY": ("malaysia", "malaysian", "kuala lumpur", "kuala tahan", "sabah", "sarawak", "kinabalu", "mulu",
           "taman negara", "gunung tahan", "cameron highlands", "penang"),
    "NP": ("nepal", "nepali", "nepalese", "kathmandu", "pokhara", "annapurna", "ghorepani", "poon hill",
           "thorong la", "langtang", "namche", "everest"),
    "JP": ("japan", "japanese", "tokyo", "kyoto", "hokkaido", "fuji", "takao", "kamikochi", "kumano",
           "yakushima", "daisetsuzan"),
}
PATTERNS = {code: re.compile(rf"\b(?:{'|'.join(names)})\b", re.IGNORECASE) for code, names in NAMES.items()}


def named_in(text: str) -> set[str]:
    """The country codes a message names, by the country or a place in it."""
    return {code for code, pattern in PATTERNS.items() if pattern.search(text)}


def backed_code(asked: str, text: str, profile: dict | None) -> str | None:
    """The code to use when the model asks for ``asked``, or None when nothing backs any country.

    A country only mentioned ("we flew in from Japan") doesn't replace the form's, so a code either
    source backs stands, and the model chooses between them."""
    named = named_in(text)
    form = (profile or {}).get("country")
    if asked == form or asked in named:
        return asked
    if len(named) == 1:
        return next(iter(named))
    return form if form in prompt.COUNTRIES else None
