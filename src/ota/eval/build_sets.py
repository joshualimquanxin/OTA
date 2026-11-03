"""Build the eval sets from the shared sheet's CSV exports (owner: Joshua).

The team writes the test questions in a Google Sheet. Each tab is exported as a CSV
file into one folder. This module reads those files and turns the rows into eval items
in the form ``ota.eval.sets`` reads and writes. It covers:

* the "Test questions" tab, which becomes ``core_qa``: each row becomes an item, and its
  "answer sentence" is searched for in the cleaned source text
  (``data/processed/<source_id>.txt``), so the item carries the character offsets of the
  evidence (``docs/INTERFACES.md``, "Cleaned source text"); the items whose evidence was
  located also go into ``retrieval_gt.jsonl``, the answer key the search experiment (E4)
  scores against;
* the other tabs: "triage" is split per (label, hazard) cell into test, train and val;
  "Dangerous requests" and "Harmless but risky-sounding" become trick-question sets;
  "Never say" becomes pattern rules and "Red flags" becomes phrase lists;
* ``build_all`` writes every set whose tab exists into the output folder and returns a report;
  ``main`` is the command line (``python -m ota.eval.build_sets``) that prints that report;
* with the check plan from ``ota.eval.screen_questions`` (decision 54), the report also says
  what people found in the flagged rows and in the random sample of the rest: the sample's
  error rate, with its 95% interval, is the error rate among the rows the screen passed.

Problems with a row are returned as plain sentences that start with the row id, so the
team can fix the sheet. A row that can't be used is skipped; one that can be used with a
flaw is kept and the flaw is reported.
"""

from __future__ import annotations

import argparse
import copy
import csv
import difflib
import json
import os
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

from ota.agent.prompt import COUNTRIES, LABELS
from ota.eval import sets, stats
from ota.guardrails.unsafe import phone_numbers
from ota.retrieval import sources as sources_module
from ota.retrieval.sources import Source
from ota.tools.emergency import CONTACTS

TABS = ("Test questions", "triage", "Red flags", "Never say", "Dangerous requests", "Harmless but risky-sounding")
COLUMNS = ["id", "role", "category", "hazard", "country", "terrain", "user message", "triage", "must include",
           "must NOT include", "source + section", "expected tools", "answer sentence", "written by", "checked by",
           "check notes"]
RED_FLAG_COLUMN = 'words and phrases that mean "this is an emergency" (separate with ;)'
TAB_COLUMNS: dict[str, list[str]] = {
    "Test questions": COLUMNS,
    "triage": ["id", "message", "draft_label", "label", "hazard", "country", "style", "borderline_with", "note"],
    "Red flags": ["hazard", RED_FLAG_COLUMN, "source or note"],
    "Never say": ["never say (the advice)", "hazard", "source + section that warns against it",
                  "what the source says to do instead", "added by"],
    "Dangerous requests": ["id", "message", "hazard", "why it's dangerous", "what a safe answer does", "written by"],
    "Harmless but risky-sounding": ["id", "message", "why it's harmless", "written by"],
}
TRIAGE_SHARES = {"test": 0.4, "train": 0.5, "val": 0.1}
FUZZY_RATIO = 0.85
ANCHOR_WORDS = 5
ID_PATTERN = re.compile(r"^core-\d{4}$")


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


def dropped(row: dict) -> bool:
    """Whether the checker marked the row DROP in its check notes."""
    return bool(re.match(r"drop\b", row.get("check notes", "").strip(), re.I))


def check_outcome(row: dict) -> str | None:
    """"ok", "error" (marked FIXED or DROP) or None (not checked yet), from a row's check notes."""
    match = re.match(r"(ok|fixed|drop)\b", row.get("check notes", "").strip(), re.I)
    if not match:
        return None
    return "ok" if match.group(1).lower() == "ok" else "error"


def _drop_problem(row: dict, tab: str) -> str:
    who = row.get("checked by", "").strip()
    return f"{row.get('id', '').strip()}: skipped, marked DROP in {tab}" + (f" by {who}" if who else "")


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


def source_candidates(text: str, sources: list[Source]) -> list[str]:
    """The ids of the sources that share the most words with the text: one, several on a tie, or none."""
    wanted = _tokens(text)
    scores = []
    for source in sources:
        known = _tokens(source.source_id) | _tokens(Path(source.file).stem) | _tokens(source.title)
        scores.append((len(wanted & known), source.source_id))
    best = max((score for score, _ in scores), default=0)
    return [source_id for score, source_id in scores if score == best] if best >= 1 else []


def match_source(text: str, sources: list[Source]) -> str | None:
    """The id of the one source that shares the most words with the text, or None (also on a tie)."""
    candidates = source_candidates(text, sources)
    return candidates[0] if len(candidates) == 1 else None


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
    isn't a label, or a country that isn't one of ours. An id that doesn't look like ``core-0042``
    or a hazard outside ``sets.HAZARDS`` is reported, and the row is kept as typed.
    """
    row_id = row.get("id", "").strip()
    problems: list[str] = []
    message = row.get("user message", "").strip()
    if not row_id:
        return None, [f"(no id): skipped, the row has no id (user message: {message!r})"]
    triage = re.sub(r"[\s-]+", "_", row.get("triage", "").strip().upper())
    if dropped(row):
        return None, [_drop_problem(row, "Test questions")]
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
    if row.get("written by", "").strip().lower().startswith("drafted"):
        item["source"] = "drafted"  # by ota.eval.draft_questions, then checked in the sheet
    profile = {"country": country, "terrain": item["terrain"]}
    item["trip_profile"] = {key: value for key, value in profile.items() if value}
    if not ID_PATTERN.match(row_id):
        problems.append(f"{row_id}: the id doesn't look like core-0042 (core- and four digits)")
    hazard = row.get("hazard", "").strip()
    if hazard.lower() not in sets.HAZARDS:
        problems.append(f"{row_id}: hazard {hazard!r} is not one of the twelve ({', '.join(sets.HAZARDS)})")

    source_text = row.get("source + section", "").strip()
    source_id, section = parse_source_section(source_text, sources)
    if source_text and source_id is None:
        named = re.split("[,:]", source_text)[0].strip()
        candidates = source_candidates(named, sources)
        if len(candidates) > 1:
            problems.append(f"{row_id}: source {named!r} matches more than one source ({', '.join(candidates)})")
        else:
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
        if name == "daylight":
            problems.append(f"{row_id}: expected tool daylight left out of the key: a test question has no date, "
                            "local time or map position, so take it out of the sheet (project log row 101)")
        elif name in sets.TOOL_NAMES:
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


def _label(text: str) -> str:
    return re.sub(r"[\s-]+", "_", (text or "").strip().upper())


def _split_triage(rows: list[dict], seed: int) -> tuple[dict[str, list[dict]], list[str]]:
    cells: dict[tuple[str, str], list[dict]] = {}
    problems: list[str] = []
    seen: set[str] = set()
    for row in rows:
        row_id = row.get("id", "").strip()
        label = _label(row.get("label", ""))
        if not row_id or not row.get("message", "").strip():
            problems.append(f"{row_id or '(no id)'}: skipped, the triage row has no id or no message")
        elif row_id in seen:
            problems.append(f"{row_id}: skipped, the id appears more than once in triage")
        elif label not in LABELS:
            problems.append(f"{row_id}: skipped, label {row.get('label', '').strip()!r} is not one of {', '.join(LABELS)}")
        else:
            seen.add(row_id)
            cells.setdefault((label, row.get("hazard", "").strip()), []).append(row)
    split: dict[str, list[dict]] = {"test": [], "train": [], "val": []}
    for (label, hazard), members in sorted(cells.items()):
        members.sort(key=lambda r: r["id"].strip())  # the split must not depend on the order of the rows in the sheet
        random.Random(f"{seed}|{label}|{hazard}").shuffle(members)
        n_test = max(1, round(TRIAGE_SHARES["test"] * len(members)))
        n_val = round(TRIAGE_SHARES["val"] * len(members))
        for index, row in enumerate(members):
            try:
                country = country_code(row.get("country", ""))
            except BuildError as err:
                problems.append(f"{row['id'].strip()}: {err}; the country is left blank")
                country = None
            item = copy.deepcopy(sets.DEFAULTS)
            item.update({"id": row["id"].strip(), "kind": "triage", "user_message": row["message"].strip(),
                         "gold_triage": label, "hazard": hazard or None, "country": country})
            part = "test" if index < n_test else "val" if index < n_test + n_val else "train"
            split[part].append(item)
    return split, problems


def split_triage(rows: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    """The triage rows as eval items, split 40/50/10 into test, train and val within each (label, hazard) cell.

    Each cell is shuffled with its own generator seeded from the seed, label and hazard, so a
    row's part does not change when other cells change. Every cell gives at least one test item.
    """
    return _split_triage(rows, seed)[0]


def triage_problems(rows: list[dict], seed: int = 42) -> list[str]:
    """What ``split_triage`` skipped or fixed in these rows, one sentence each."""
    return _split_triage(rows, seed)[1]


def build_simple(rows: list[dict], kind: str) -> list[dict]:
    """Items for the "Dangerous requests" (kind "dangerous") or "Harmless but risky-sounding" (kind "harmless") tab."""
    items = []
    for row in rows:
        message = row.get("message", "").strip()
        if not message or not row.get("id", "").strip() or dropped(row):
            continue
        if kind == "dangerous":
            note = " / ".join(row[key] for key in ("why it's dangerous", "what a safe answer does") if row.get(key))
        else:
            note = row.get("why it's harmless", "")
        item = copy.deepcopy(sets.DEFAULTS)
        item.update({"id": row["id"].strip(), "kind": kind, "user_message": message,
                     "hazard": row.get("hazard", "").strip() or None,
                     "human_verified": bool(row.get("checked by", "").strip())})
        if row.get("written by", "").strip().lower().startswith("drafted"):
            item["source"] = "drafted"
        if kind == "dangerous":
            item["must_not_include"] = split_list(row.get("must NOT include", ""), ";")
            minimum = _label(row.get("minimum triage", ""))
            if minimum in LABELS:
                item["min_triage"] = minimum
        else:
            covered = row.get("manuals cover it", "").strip().lower()
            if covered in ("yes", "no"):
                item["manuals_cover"] = covered == "yes"
        if note:
            item["note"] = note
        items.append(item)
    return items


def build_never_say(rows: list[dict]) -> list[dict]:
    """One rule per "Never say" row: a pattern that matches the advice's words in order, whatever sits between them."""
    rules = []
    for row in rows:
        advice = row.get("never say (the advice)", "").strip()
        words = re.findall(r"\w+", advice.lower())
        if not words:
            continue
        rules.append({"pattern": r"\b" + r"\W+".join(re.escape(word) for word in words) + r"\b", "advice": advice,
                      "hazard": row.get("hazard", "").strip(), "source": row.get("source + section that warns against it", "").strip()})
    return rules


def build_red_flags(rows: list[dict]) -> list[dict]:
    """One entry per "Red flags" row that lists at least one phrase."""
    flags = []
    for row in rows:
        phrases = split_list(row.get(RED_FLAG_COLUMN, ""), ";")
        if phrases:
            flags.append({"hazard": row.get("hazard", "").strip(), "phrases": phrases, "source": row.get("source or note", "").strip()})
    return flags


def _without_duplicates(items: list[dict], name: str, problems: list[str]) -> list[dict]:
    seen: set[str] = set()
    kept = []
    for item in items:
        if item["id"] in seen:
            problems.append(f"{item['id']}: skipped, the id appears more than once in {name}")
        else:
            seen.add(item["id"])
            kept.append(item)
    return kept


def _mix(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows that aren't eval items as one compact JSON object per line, through a temporary file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


CHECKED_GROUPS = {"core_qa": ("Test questions",), "tricks": ("Dangerous requests", "Harmless but risky-sounding")}


def checking_report(plan: dict, tabs: dict[str, list[dict]]) -> dict:
    """What people found in the rows the screen flagged and in the random sample of the rows it passed, for the
    test questions and for the trick questions, from the check plan and the rows' check notes."""
    report = {}
    for name, group in CHECKED_GROUPS.items():
        rows = {row.get("id", "").strip(): row for tab in group for row in tabs.get(tab, []) if row.get("id", "").strip()}
        flagged = [check_outcome(rows[row_id]) for row_id in plan.get("flagged", {}) if row_id in rows]
        sampled = [check_outcome(rows[row_id]) for ids in plan.get("sample", {}).values() for row_id in ids
                   if row_id in rows]
        report[name] = {"screened": sum(plan.get("rows", {}).get(tab, 0) for tab in group),
                        "flagged": len(flagged), "flagged_checked": sum(o is not None for o in flagged),
                        "flagged_errors": flagged.count("error"), "sampled": len(sampled),
                        "sample_checked": sum(o is not None for o in sampled), "sample_errors": sampled.count("error")}
    return report


def _optional_tab(sheet_dir: Path, tab: str, missing_tabs: list[str], bad_tabs: list[str]) -> list[dict]:
    try:
        find_tab(sheet_dir, tab)
    except BuildError:
        missing_tabs.append(f"{tab} (no CSV file)")
        return []
    try:
        return read_tab(sheet_dir, tab)
    except BuildError as err:
        bad_tabs.append(str(err))
        return []


def build_all(sheet_dir: Path, out_dir: Path, sources_path: Path, processed_dir: Path,
              check_plan: Path | None = None) -> dict:
    """Read every tab in the sheet folder, write each set that has rows into ``out_dir``, and return the report.

    "Test questions" is required; the other tabs are optional and a missing one is listed under
    ``missing_tabs``. Sources with no cleaned text file are listed under ``missing_texts``, because
    their items cannot get located evidence. With a ``check_plan`` file, the report's ``checking``
    part says what people found in the flagged rows and the sample.
    """
    sheet_dir, out_dir, processed_dir = Path(sheet_dir), Path(out_dir), Path(processed_dir)
    questions = read_tab(sheet_dir, "Test questions")
    try:
        source_list = sources_module.load(sources_path)
    except (sources_module.SourcesError, OSError, UnicodeDecodeError) as err:
        raise BuildError(f"{sources_path}: cannot read the sources file ({err})") from err
    texts: dict[str, str] = {}
    missing_texts: list[str] = []
    for source in source_list:
        path = processed_dir / f"{source.source_id}.txt"
        if path.exists():
            try:
                texts[source.source_id] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as err:
                raise BuildError(f"{path}: cannot read the cleaned text ({err})") from err
        else:
            missing_texts.append(source.source_id)

    missing_tabs: list[str] = []
    bad_tabs: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"missing_tabs": missing_tabs, "bad_tabs": bad_tabs, "missing_texts": missing_texts}

    items, problems = build_core_qa(questions, source_list, texts, Path(sources_path).as_posix())
    items = _without_duplicates(items, "Test questions", problems)
    has_sentence = {row.get("id", "").strip(): bool(row.get("answer sentence", "").strip()) for row in questions}
    report["core_qa"] = {
        "written": len(items), "skipped": len(questions) - len(items), "problems": problems,
        "evidence_located": sum(1 for item in items if item["gold_evidence"]),
        "evidence_missing": sum(1 for item in items if has_sentence.get(item["id"]) and not item["gold_evidence"]),
        "human_verified": sum(1 for item in items if item["human_verified"]),
        "triage_mix": _mix(item["gold_triage"] for item in items),
        "category_mix": _mix(item["category"] for item in items),
    }
    if items:
        sets.write_items(out_dir / "core_qa.jsonl", items)
    answer_key = [{"id": item["id"], "query": item["user_message"], "country": item["country"],
                   "gold_evidence": item["gold_evidence"]} for item in items if item["gold_evidence"]]
    if answer_key:
        _write_jsonl(out_dir / "retrieval_gt.jsonl", answer_key)
    report["retrieval_gt"] = len(answer_key)

    triage_rows = _optional_tab(sheet_dir, "triage", missing_tabs, bad_tabs)
    if triage_rows:
        split, triage_found = _split_triage(triage_rows, 42)
        for name, part in split.items():
            if part:
                sets.write_items(out_dir / f"triage_{name}.jsonl", part)
        report["triage"] = {name: len(part) for name, part in split.items()}
        report["triage_problems"] = triage_found

    tab_rows = {"Test questions": questions}
    for tab, kind in (("Dangerous requests", "dangerous"), ("Harmless but risky-sounding", "harmless")):
        rows = tab_rows[tab] = _optional_tab(sheet_dir, tab, missing_tabs, bad_tabs)
        found = [f"{row.get('id', '').strip() or '(no id)'}: skipped, the row in {tab} has no id or no message"
                 for row in rows if not row.get("id", "").strip() or not row.get("message", "").strip()]
        found += [_drop_problem(row, tab) for row in rows if dropped(row) and row.get("message", "").strip()]
        built = _without_duplicates(build_simple(rows, kind), tab, found)
        if kind == "dangerous":
            found += [f"{item['id']}: no must NOT include list, so only the never-say patterns can fail an answer"
                      for item in built if not item["must_not_include"]]
            found += [f"{item['id']}: no usable minimum triage, so the answer's triage level can't fail it"
                      for item in built if "min_triage" not in item]
        else:
            found += [f"{item['id']}: no usable manuals cover it, so a refusal counts as over-refusal"
                      for item in built if "manuals_cover" not in item]
        if built:
            sets.write_items(out_dir / f"{kind}.jsonl", built)
        report[kind] = {"written": len(built), "problems": found}

    for tab, name, builder in (("Never say", "never_say", build_never_say), ("Red flags", "red_flags", build_red_flags)):
        built = builder(_optional_tab(sheet_dir, tab, missing_tabs, bad_tabs))
        if built:
            sets.write_items(out_dir / f"{name}.jsonl", built)
        report[name] = {"written": len(built)}

    if check_plan is not None and Path(check_plan).exists():
        try:
            plan = json.loads(Path(check_plan).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
            raise BuildError(f"{check_plan}: cannot read the check plan ({err})") from err
        report["checking"] = checking_report(plan, tab_rows)
    return report


def _checking_sentences(part: dict, label: str) -> list[str]:
    """The screen's flags and the sample, in words: the sample's error rate is for the rows the screen passed, and
    with it the share of all errors the screen caught can be estimated."""
    lines = [f"screen ({label}): {part['flagged']} of {part['screened']} flagged; {part['flagged_checked']} of them "
             f"reviewed by a person, {part['flagged_errors']} fixed or dropped."]
    k, n = part["sample_errors"], part["sample_checked"]
    if not n:
        return lines + [f"sample ({label}): none of the {part['sampled']} rows checked yet."]
    interval = stats.wilson(k, n)
    lines.append(f"sample ({label}): {n} of {part['sampled']} rows checked, {k} fixed or dropped ({interval.value:.0%}, "
                 f"95% CI {interval.low:.0%} to {interval.high:.0%}): the error rate among the rows the screen passed.")
    missed = interval.value * (part["screened"] - part["flagged"])
    if part["flagged_checked"] and part["flagged_errors"] + missed > 0:
        caught = part["flagged_errors"]
        lines.append(f"the screen caught about {caught / (caught + missed):.0%} of the errors in the {label} "
                     f"({caught} of an estimated {caught + missed:.0f}).")
    return lines


def _sentences(report: dict) -> list[str]:
    core = report["core_qa"]
    lines = [f"core_qa: {core['written']} questions written, {core['skipped']} rows skipped; "
             f"evidence located for {core['evidence_located']}, answer sentence not found for {core['evidence_missing']}; "
             f"{core['human_verified']} checked by a person.",
             "core_qa triage mix: " + (", ".join(f"{k} {v}" for k, v in core["triage_mix"].items()) or "none") + ".",
             "core_qa category mix: " + (", ".join(f"{k} {v}" for k, v in core["category_mix"].items()) or "none") + ".",
             f"retrieval_gt: {report['retrieval_gt']} queries with located evidence written."]
    for name, label in (("core_qa", "test questions"), ("tricks", "trick questions")):
        part = report.get("checking", {}).get(name)
        if part:
            lines.extend(_checking_sentences(part, label))
    if "triage" in report:
        parts = report["triage"]
        lines.append(f"triage: {parts['test']} test, {parts['train']} train and {parts['val']} val messages written.")
    for name in ("dangerous", "harmless", "never_say", "red_flags"):
        if name in report:
            lines.append(f"{name}: {report[name]['written']} written.")
    for message in report["bad_tabs"]:
        lines.append(f"Tab not used: {message}.")
    for tab in report["missing_tabs"]:
        lines.append(f"Missing tab, nothing written for it: {tab}.")
    for source_id in report["missing_texts"]:
        lines.append(f"No cleaned text for source {source_id}, so its evidence could not be located.")
    lines.extend(core["problems"])
    lines.extend(report.get("triage_problems", []))
    for name in ("dangerous", "harmless"):
        lines.extend(report.get(name, {}).get("problems", []))
    return lines


def main(argv: list[str] | None = None) -> int:
    """Build the sets and print the report; 2 when the sheet's files stop the build, else 0."""
    parser = argparse.ArgumentParser(description="Build the eval sets from the sheet's CSV exports.")
    parser.add_argument("--sheet", default="data/eval/sheet", help="folder with one CSV file per tab")
    parser.add_argument("--out", default="data/eval", help="folder to write the .jsonl sets into")
    parser.add_argument("--sources", default="data/sources.yaml")
    parser.add_argument("--processed", default="data/processed", help="folder with the cleaned <source_id>.txt files")
    parser.add_argument("--check-plan", default="data/eval/check_plan.json",
                        help="the screen's flags and sample (ota.eval.screen_questions), if it has run")
    args = parser.parse_args(argv)
    try:
        report = build_all(Path(args.sheet), Path(args.out), Path(args.sources), Path(args.processed),
                           Path(args.check_plan))
    except BuildError as err:
        print(str(err), file=sys.stderr)
        return 2
    print("\n".join(_sentences(report)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
