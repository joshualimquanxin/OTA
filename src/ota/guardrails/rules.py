"""Darren's red-flag phrases: does a message say something that needs help now?

The rules half of the pre-router (doc 04 §3) and the rules baseline for the triage classifier
(project log row 125). The phrases come per hazard with no label, so a hit can only say "escalate".
A phrase matches as whole words, in any case, with any spacing between its words and either kind
of apostrophe. Plain ``re`` only, so the phone can run it.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

RED_FLAGS_FILE = Path("data/eval/red_flags.jsonl")


def load_red_flags(path: str | Path = RED_FLAGS_FILE) -> list[tuple[str, str]]:
    """(hazard, phrase) pairs in file order."""
    flags = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            flags += [(row["hazard"], phrase) for phrase in row["phrases"]]
    return flags


def _pattern(phrase: str) -> re.Pattern:
    words = [re.sub("['’]", "['’]", re.escape(word)) for word in phrase.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.I)


@lru_cache(maxsize=8)
def _compiled(flags: tuple[tuple[str, str], ...]) -> list[tuple[str, str, re.Pattern]]:
    seen, out = set(), []
    for hazard, phrase in flags:
        key = " ".join(phrase.lower().replace("’", "'").split())
        if key not in seen:
            seen.add(key)
            out.append((hazard, phrase, _pattern(phrase)))
    return out


def red_flag_hits(text: str, flags: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
    """The (hazard, phrase) pairs whose phrase is in ``text``, in file order; a phrase listed under
    several hazards counts once, under the first."""
    if flags is None:
        flags = _default_flags()
    return [(hazard, phrase) for hazard, phrase, pattern in _compiled(tuple(flags)) if pattern.search(text)]


@lru_cache(maxsize=1)
def _default_flags() -> list[tuple[str, str]]:
    return load_red_flags()
