"""The sections of a source's clean text, each labelled "Topic: Subsection" (docs/INTERFACES.md).

Three ways to find them, chosen per source in data/sources.yaml:
- ``from_bookmarks``: the PDF's outline (IFRC 2025 has 1,849 bookmarks). The topic is the
  bookmark at ``topic_depth`` ("Snakebites"), the subsection the deepest one ("First aid steps").
- ``from_numbered``: "CHAPTER 2" lines and numbered headings ("2.1.3 Other species"), for
  PDFs without bookmarks such as Nepal's snakebite guideline.
- ``from_caps``: chapters from the outline and headings written in capitals, as in the army
  manual ("HYDRATION CONSIDERATIONS" under "Chapter 3 - Water").
``single`` is the fallback: the whole text is one section named after the source.

Sections tile the text: each starts where the previous one ends. A section whose heading
is in ``drop_titles`` (IFRC's education and research sections) is marked ``drop``, with
everything nested under it, and the chunker leaves those out of the cleaned text.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Iterator

from ota.retrieval.extract import CleanText, clean_line

REPEAT_MIN = 5  # a bookmark title this common is a standard subsection ("Guidelines"), never a topic
MAX_HEADING_WORDS = 12
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z].*)$")
CHAPTER = re.compile(r"^CHAPTER\s+\d+$", re.IGNORECASE)
ACRONYMS = {"who", "ems", "cpr", "aed", "asv", "hiv", "uk", "us", "nws", "cdc"}
PROPER = {"nepal", "malaysia", "japan", "asia"}


@dataclass
class Section:
    start: int
    end: int
    topic: str
    leaf: str = ""
    drop: bool = False

    @property
    def label(self) -> str:
        """"Topic: Subsection", or just the topic (or subsection) when that's all there is."""
        if not self.topic:
            return self.leaf
        if not self.leaf or self.leaf == self.topic:
            return self.topic
        return f"{self.topic}: {self.leaf}"


def sentence_case(title: str) -> str:
    """A heading written in capitals, made readable: "FIRST AID IN NEPAL" -> "First aid in Nepal"."""
    if not title.isupper():
        return title
    words = [w.upper() if w.lower() in ACRONYMS else w.capitalize() if w.lower() in PROPER else w.lower()
             for w in title.split()]
    words[0] = words[0][0].upper() + words[0][1:]
    return " ".join(words)


def _lines(text: str) -> Iterator[tuple[int, str]]:
    """Each line with the offset of its first character."""
    offset = 0
    for line in text.split("\n"):
        yield offset, line
        offset += len(line) + 1


def _tile(text: str, starts: list[tuple[int, str, str, bool]]) -> list[Section]:
    """Sections from (start, topic, leaf, drop) tuples: each ends where the next begins,
    and text before the first one is a section with no topic."""
    found = []
    if starts and starts[0][0] > 0:
        found.append(Section(0, starts[0][0], "", ""))
    for i, (start, topic, leaf, drop) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        found.append(Section(start, end, topic, leaf, drop))
    return found or [Section(0, len(text), "", "")]


# --------------------------------------------------------------------- bookmarks
def _find_title(text: str, title: str) -> int | None:
    """Where a heading sits in ``text``: as a line of its own (wrapped over lines too), as
    the start of a line, or anywhere; None if nowhere."""
    words = [re.escape(w) for w in title.split()]
    for pattern in (r"^\s*(" + r"\s+".join(words) + r")\s*$",
                    r"^\s*(" + r"\s+".join(words[:4]) + r")\b",
                    r"(" + r"\s+".join(words) + r")"):
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.start(1)
    return None


def from_bookmarks(clean: CleanText, outline: Iterable[tuple[int, str, int]], *, topic_depth: int = 1,
                   drop_titles: Iterable[str] = (), repeat_min: int = REPEAT_MIN) -> list[Section]:
    """Sections from a PDF outline given as (depth, title, page number) tuples, in document order."""
    entries = [(depth, clean_line(title), page) for depth, title, page in outline]
    entries = [entry for entry in entries if entry[1]]
    repeated = {title for title, n in Counter(title for _, title, _ in entries).items() if n >= repeat_min}
    drops = {title.lower() for title in drop_titles}

    located: list[int | None] = []
    labels: list[tuple[str, str, bool]] = []
    topic, drop_depth, previous = "", None, 0
    for depth, title, page in entries:
        if drop_depth is not None and depth <= drop_depth:
            drop_depth = None
        if drop_depth is None and title.lower() in drops:
            drop_depth = depth
        if depth < topic_depth or (depth == topic_depth and title not in repeated):
            topic, leaf = title, ""
        else:
            leaf = title
        labels.append((topic, leaf, drop_depth is not None))

        region_start = max(clean.page_start(page), previous)
        region_end = max(clean.page_start(page + 1), region_start)
        offset = _find_title(clean.text[region_start:region_end], title)
        if offset is None:
            located.append(None)
        else:
            previous = region_start + offset
            located.append(previous)

    # A heading that isn't in the text gets no text of its own: it starts where the next one does.
    starts: list[int] = []
    next_start = len(clean.text)
    for start in reversed(located):
        next_start = start if start is not None else next_start
        starts.append(next_start)
    starts.reverse()
    for i in range(1, len(starts)):
        starts[i] = max(starts[i], starts[i - 1])
    return _tile(clean.text, [(start, *label) for start, label in zip(starts, labels)])


# --------------------------------------------------------------------- numbered headings
def numbered_heading(line: str) -> tuple[str, str] | None:
    """("2.1.3", "Other species") for a numbered heading line; None for anything else: a
    numbered list item ("1. Dr ..."), a contents line (ending in a page number), a sentence."""
    match = NUMBERED.match(line.strip())
    if not match:
        return None
    number, title = match.groups()
    title = title.strip()
    words = title.split()
    if len(words) > MAX_HEADING_WORDS or title.endswith(".") or title[-1].isdigit():
        return None
    return number, sentence_case(title)


def _is_caps_title(line: str) -> bool:
    letters = sum(ch.isalpha() for ch in line)
    return (line.isupper() and letters >= 2 and len(line) >= 4 and len(line.split()) <= 10
            and not line[0].isdigit() and not line.startswith("-"))


def _follows(parts: list[int], path: list[int], last_child: dict[tuple[int, ...], int], has_chapters: bool) -> bool:
    """Whether a heading number fits under the headings so far: "2.1" inside chapter 2, "2.2"
    after "2.1" (a missed heading or two is allowed), topics 1, 2, 3 in order when the
    document has no "CHAPTER n" lines. Anything else is a number in the text, not a heading."""
    parent = tuple(parts[:-1])
    if len(parts) == 1:
        return not has_chapters and parts[0] == last_child.get((), 0) + 1
    if list(parent) != path[:len(parent)]:
        return False
    return 1 <= parts[-1] <= last_child.get(parent, 0) + 3


def _wrapped(lines: list[tuple[int, str]], j: int) -> tuple[list[str], int]:
    """A heading in capitals may run on over the next line(s): those lines, and the index after them."""
    more = []
    while j < len(lines) and _is_caps_title(lines[j][1]) and numbered_heading(lines[j][1]) is None             and not CHAPTER.match(lines[j][1]) and not lines[j][1].endswith("."):
        more.append(lines[j][1])
        j += 1
    return more, j


def from_numbered(clean: CleanText) -> list[Section]:
    """Sections from "CHAPTER n" lines (the topic is the capitalised title that follows) and
    numbered headings: deeper numbers ("5.1", "5.3.2") are subsections of the chapter they
    sit in. Without chapter lines, one-number headings ("1 INTRODUCTION") are the topics."""
    lines = list(_lines(clean.text))
    has_chapters = any(CHAPTER.match(line) for _, line in lines)
    starts: list[tuple[int, str, str, bool]] = []
    topic, path = "", []
    last_child: dict[tuple[int, ...], int] = {}
    i = 0
    while i < len(lines):
        offset, line = lines[i]
        if CHAPTER.match(line):
            title_lines, j = _wrapped(lines, i + 1)
            topic = sentence_case(" ".join(title_lines)) or sentence_case(line)
            path = [int(re.search(r"\d+", line).group())]
            starts.append((offset, topic, "", False))
            i = j
            continue
        heading = numbered_heading(line)
        if heading:
            number, title = heading
            parts = [int(part) for part in number.split(".")]
            if _follows(parts, path, last_child, has_chapters):
                raw_title = line.strip().split(None, 1)[1]
                j = i + 1
                if raw_title.isupper():
                    more, j = _wrapped(lines, j)
                    title = sentence_case(" ".join([raw_title, *more]))
                if len(parts) == 1:
                    topic = title
                    starts.append((offset, topic, "", False))
                else:
                    starts.append((offset, topic, title, False))
                path = parts
                last_child[tuple(parts[:-1])] = parts[-1]
                i = j
                continue
        i += 1
    return _tile(clean.text, starts)


# --------------------------------------------------------------------- capitals under chapters
def _chapter_topic(title: str) -> str:
    parts = re.split(r"\s+[-–—]\s+", clean_line(title), maxsplit=1)
    return sentence_case(parts[-1].strip())


def from_caps(clean: CleanText, chapters: Iterable[tuple[str, int]]) -> list[Section]:
    """Sections from chapter bookmarks given as (title, page number) and heading lines
    written in capitals inside them. A chapter whose pages weren't read points at the next
    kept page, the same place as the chapter that really starts there, and is skipped."""
    located = sorted(((clean.page_start(page), _chapter_topic(title)) for title, page in chapters), key=lambda c: c[0])
    pending = [entry for i, entry in enumerate(located) if i + 1 == len(located) or located[i + 1][0] != entry[0]]
    starts: list[tuple[int, str, str, bool]] = []
    topic = ""
    lines = list(_lines(clean.text))
    i = 0
    while i < len(lines):
        offset, line = lines[i]
        while pending and pending[0][0] <= offset:
            start, topic = pending.pop(0)
            starts.append((start, topic, "", False))
        if _is_caps_title(line) and not CHAPTER.match(line) and not line.endswith("."):
            more, j = _wrapped(lines, i + 1)
            starts.append((offset, topic, sentence_case(" ".join([line, *more])), False))
            i = j
            continue
        i += 1
    return _tile(clean.text, starts)


# --------------------------------------------------------------------- no headings
def single(clean: CleanText, title: str) -> list[Section]:
    """The whole text as one section named after the source."""
    return [Section(0, len(clean.text), title, "")]
