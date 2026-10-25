"""Build the eval sets from the shared sheet's CSV exports (owner: Joshua).

The team writes the test questions in a Google Sheet. Each tab is exported as a CSV
file into one folder. This module reads those files and turns the rows into eval items
in the form ``ota.eval.sets`` reads and writes. It covers:

* the "Test questions" tab, which becomes ``core_qa``: each row becomes an item, and its
  "answer sentence" is searched for in the cleaned source text
  (``data/processed/<source_id>.txt``), so the item carries the character offsets of the
  evidence (``docs/INTERFACES.md``, "Cleaned source text");
* the other tabs (red flags, never say, dangerous requests, harmless but risky-sounding,
  triage) and the command line.

Problems with a row are returned as plain sentences that start with the row id, so the
team can fix the sheet. A row that can't be used is skipped; one that can be used with a
flaw is kept and the flaw is reported.
"""

from __future__ import annotations

import copy
import csv
import difflib
import re
from functools import lru_cache
from pathlib import Path

from ota.agent.prompt import COUNTRIES, LABELS
from ota.eval import sets
from ota.guardrails.unsafe import phone_numbers
from ota.retrieval.sources import Source
from ota.tools.emergency import CONTACTS

TABS = ("Test questions", "triage", "Red flags", "Never say", "Dangerous requests", "Harmless but risky-sounding")
COLUMNS = ["id", "role", "category", "hazard", "country", "terrain", "user message", "triage", "must include",
           "must NOT include", "source + section", "expected tools", "answer sentence", "written by", "checked by",
           "check notes"]
TAB_COLUMNS: dict[str, list[str]] = {"Test questions": COLUMNS}
FUZZY_RATIO = 0.85
ANCHOR_WORDS = 5


class BuildError(ValueError):
    """Something in the sheet's files that stops the sets from being built."""


def find_tab(sheet_dir: Path, tab: str) -> Path:
    """The one CSV file for a tab: named ``<tab>.csv`` or ``<anything> - <tab>.csv`` (Google's export)."""
    sheet_dir = Path(sheet_dir)
    wanted = tab.lower()
    found = sorted(path for path in sheet_dir.glob("*.csv")
                   if path.stem.lower() == wanted or path.stem.lower().endswith(" - " + wanted))
    if not found:
        raise BuildError(f"{sheet_dir}: no CSV file for the tab {tab!r}")
    if len(found) > 1:
        names = ", ".join(path.name for path in found)
        raise BuildError(f"{sheet_dir}: more than one CSV file for the tab {tab!r} ({names})")
    return found[0]


def read_tab(sheet_dir: Path, tab: str) -> list[dict]:
    """The rows of a tab as dicts, with names and values stripped and blank rows dropped."""
    path = find_tab(sheet_dir, tab)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = [(name or "").strip() for name in (reader.fieldnames or [])]
        missing = [column for column in TAB_COLUMNS.get(tab, []) if column not in names]
        if missing:
            raise BuildError(f"{path}: the tab {tab!r} has no column {', '.join(repr(m) for m in missing)}")
        rows = []
        for record in reader:
            row = {(key or "").strip(): (value or "").strip() for key, value in record.items() if key is not None}
            if any(row.values()):
                rows.append(row)
    return rows


def split_list(text: str, separators: str = ";") -> list[str]:
    """Split on any of the separator characters, strip each part and drop the blank ones."""
    parts = re.split("[" + re.escape(separators) + "]", text or "")
    return [part.strip() for part in parts if part.strip()]


def country_code(text: str) -> str | None:
    """MY, NP or JP from a code or a country name; None when blank; BuildError for anything else."""
    word = (text or "").strip()
    if not word:
        return None
    for code, name in COUNTRIES.items():
        if word.lower() in (code.lower(), name.lower()):
            return code
    known = ", ".join(f"{code} ({name})" for code, name in COUNTRIES.items())
    raise BuildError(f"country {word!r} is not one of {known}")


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+|\d+", text.lower()))


def match_source(text: str, sources: list[Source]) -> str | None:
    """The id of the one source that shares the most words with the text, or None (also on a tie)."""
    wanted = _tokens(text)
    scores = []
    for source in sources:
        known = _tokens(source.source_id) | _tokens(Path(source.file).stem) | _tokens(source.title)
        scores.append((len(wanted & known), source.source_id))
    if not scores:
        return None
    best = max(score for score, _ in scores)
    winners = [source_id for score, source_id in scores if score == best]
    return winners[0] if best >= 1 and len(winners) == 1 else None


def parse_source_section(text: str, sources: list[Source]) -> tuple[str | None, str]:
    """Split "IFRC 2025, Snakebites: First aid" into the source id and the section.

    The source part is everything before the first comma or colon.
    """
    match = re.search(r"[,:]", text or "")
    if match:
        source_part, section = text[:match.start()], text[match.end():]
    else:
        source_part, section = text or "", ""
    return match_source(source_part, sources), section.strip()


@lru_cache(maxsize=8)
def _collapse(text: str) -> tuple[str, tuple[int, ...]]:
    """The text lower-cased with each run of white space as one space, and where each character came from."""
    chars: list[str] = []
    origin: list[int] = []
    previous_space = False
    for index, char in enumerate(text):
        if char.isspace():
            if not previous_space:
                chars.append(" ")
                origin.append(index)
            previous_space = True
        else:
            for lowered in char.lower():
                chars.append(lowered)
                origin.append(index)
            previous_space = False
    return "".join(chars), tuple(origin)


def _span(collapsed: str, origin: tuple[int, ...], start: int, end: int) -> tuple[int, int] | None:
    """Map a span of the collapsed text back to the original, ignoring spaces at its edges."""
    while start < end and collapsed[start] == " ":
        start += 1
    while end > start and collapsed[end - 1] == " ":
        end -= 1
    if start >= end:
        return None
    return origin[start], origin[end - 1] + 1


def _occurrences(haystack: str, needle: str) -> list[int]:
    found, at = [], haystack.find(needle)
    while at != -1:
        found.append(at)
        at = haystack.find(needle, at + 1)
    return found


def locate(text: str, sentence: str) -> tuple[int, int] | None:
    """Where a sentence sits in the text, as (start, end) offsets into the original text, or None.

    First an exact search that ignores case and the amount of white space. If that fails,
    the first five words and then the last five are looked up, each hit is widened to the
    sentence's length, and the closest window (ratio 0.85 or more) wins.
    """
    collapsed, origin = _collapse(text)
    target = " ".join(sentence.lower().split())
    if not target:
        return None
    at = collapsed.find(target)
    if at != -1:
        return _span(collapsed, origin, at, at + len(target))
    words = target.split()
    best_ratio, best = 0.0, None
    for anchor, from_end in ((" ".join(words[:ANCHOR_WORDS]), False), (" ".join(words[-ANCHOR_WORDS:]), True)):
        for hit in _occurrences(collapsed, anchor):
            start = hit + len(anchor) - len(target) if from_end else hit
            start = max(0, start)
            end = min(len(collapsed), start + len(target))
            ratio = difflib.SequenceMatcher(None, collapsed[start:end], target).ratio()
            if ratio > best_ratio:
                best_ratio, best = ratio, (start, end)
    if best is None or best_ratio < FUZZY_RATIO:
        return None
    return _span(collapsed, origin, *best)


def _must_include(text: str) -> list[dict]:
    entries = []
    for entry in split_list(text, ";"):
        phrasings = split_list(entry, "|")
        if phrasings:
            entries.append({"action": phrasings[0], "any_of": phrasings})
    return entries


def parse_row(row: dict, sources: list[Source], texts: dict[str, str],
              sources_name: str = "data/sources.yaml") -> tuple[dict | None, list[str]]:
    """One "Test questions" row as an eval item, and the problems found in it.

    The item is None when the row can't be used: no id, no user message, no triage, a triage that
    isn't a label, or a country that isn't one of ours.
    """
    row_id = row.get("id", "").strip()
    problems: list[str] = []
    message = row.get("user message", "").strip()
    if not row_id:
        return None, [f"(no id): skipped, the row has no id (user message: {message!r})"]
    triage = re.sub(r"[\s-]+", "_", row.get("triage", "").strip().upper())
    if not message or not triage:
        return None, [f"{row_id}: skipped, the user message or triage is blank"]
    if triage not in LABELS:
        return None, [f"{row_id}: skipped, triage {row.get('triage', '').strip()!r} is not one of {', '.join(LABELS)}"]
    try:
        country = country_code(row.get("country", ""))
    except BuildError as err:
        return None, [f"{row_id}: skipped, {err}"]

    item = copy.deepcopy(sets.DEFAULTS)
    item.update({"id": row_id, "user_message": message, "gold_triage": triage, "country": country,
                 "category": row.get("category", "").strip() or None, "hazard": row.get("hazard", "").strip() or None,
                 "terrain": row.get("terrain", "").strip() or None,
                 "human_verified": bool(row.get("checked by", "").strip())})
    profile = {"country": country, "terrain": item["terrain"]}
    item["trip_profile"] = {key: value for key, value in profile.items() if value}

    source_text = row.get("source + section", "").strip()
    source_id, section = parse_source_section(source_text, sources)
    if source_text and source_id is None:
        named = re.split("[,:]", source_text)[0].strip()
        problems.append(f"{row_id}: source {named!r} not in {sources_name}")
    evidence = {"source_id": source_id, "section": section} if source_id else None

    item["must_include"] = _must_include(row.get("must include", ""))
    if evidence:
        for entry in item["must_include"]:
            entry["evidence"] = dict(evidence)
    item["must_not_include"] = split_list(row.get("must NOT include", ""), ";")
    if country:
        allowed = [entry["number"] for entry in CONTACTS[country]["numbers"]]
        for entry in item["must_include"]:
            for number in dict.fromkeys(n for phrasing in entry["any_of"] for n in phone_numbers(phrasing)):
                if number not in allowed:
                    problems.append(f"{row_id}: must-include number {number} is not one of "
                                    f"{CONTACTS[country]['country']}'s emergency numbers ({', '.join(allowed)})")

    for name in split_list(row.get("expected tools", ""), ",;"):
        if name in sets.TOOL_NAMES:
            item["expected_tools"].append(name)
        else:
            problems.append(f"{row_id}: expected tool {name!r} is not one of the tools in prompt.TOOLS")

    sentence = row.get("answer sentence", "").strip()
    if sentence and source_id and source_id in texts:
        span = locate(texts[source_id], sentence)
        if span is None:
            problems.append(f"{row_id}: answer sentence not found in {source_id}")
        else:
            item["gold_evidence"] = [{**evidence, "char_start": span[0], "char_end": span[1]}]
    return item, problems


def build_core_qa(rows: list[dict], sources: list[Source], texts: dict[str, str],
                  sources_name: str = "data/sources.yaml") -> tuple[list[dict], list[str]]:
    """The core_qa items from the "Test questions" rows, and every problem found, in row order."""
    items: list[dict] = []
    problems: list[str] = []
    for row in rows:
        item, found = parse_row(row, sources, texts, sources_name)
        problems.extend(found)
        if item is not None:
            items.append(item)
    return items, problems
