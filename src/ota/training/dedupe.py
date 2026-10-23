"""Spotting messages that say the same thing in nearly the same words."""

from __future__ import annotations

import difflib
import re

NEAR = 0.9  # similarity (0 to 1) at which two messages count as the same


def normal(text: str) -> str:
    """Lowercase letters and digits only, so punctuation and spacing don't count."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def same(a: str, b: str) -> bool:
    """Whether two ``normal`` texts are the same, or nearly."""
    if a == b:
        return True
    matcher = difflib.SequenceMatcher(None, a, b)
    return matcher.quick_ratio() >= NEAR and matcher.ratio() >= NEAR


class Seen:
    """The texts kept so far; ``repeats`` says whether a new one adds nothing."""

    def __init__(self) -> None:
        self._texts: list[str] = []

    def repeats(self, text: str) -> bool:
        """True if ``text`` is the same as, or nearly, one already kept; else keeps it."""
        text = normal(text)
        if any(same(text, other) for other in self._texts):
            return True
        self._texts.append(text)
        return False
