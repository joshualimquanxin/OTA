"""From a PDF's pages to clean text (docs/INTERFACES.md, "Cleaned source text").

pypdf's layout mode keeps words whole (its default mode writes "mil ky" for "milky") but
pads lines with spaces, so every line is tidied: ligatures and zero-width spaces fixed,
indentation and double spaces removed, bullet glyphs turned into dashes. Lines that repeat
at the top or bottom of many pages (running headers, footers) and bare page numbers are
dropped, and a word broken at a line end is joined again.

The result is one string per source with the start offset of every page, so the sections
module can turn a bookmark's page into a position in the text.
"""

from __future__ import annotations

import bisect
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ZERO_WIDTH = re.compile(r"[​‌‍⁠﻿­]")
GLYPH_BULLET = re.compile(r"^(?:[●•○■▪◦‣►▶–—]|[zx](?=\s{2}))\s+")  # "z" and "x" are a symbol font's bullets
SPACES = re.compile(r"\s+")
PAGE_TOKEN = re.compile(r"^(?:\d+(?:-\d+)?|[ivxlc]+|\||[.\-–—])$")  # "19", "3-2", "ix", separators
EDGE = 3  # lines at the top and bottom of a page that may be a header, footer or page number
# A running header or footer is at the edge of most pages; a subsection heading that opens a page
# now and then ("Key action" starts 56 of IFRC's 412 pages) is not.
MIN_REPEATS = 4
PAGE_SHARE = 0.3


# --------------------------------------------------------------------- lines
def clean_line(line: str) -> str:
    """One line of layout-mode text, tidied."""
    line = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", line)).replace(" ", " ").strip()
    line = GLYPH_BULLET.sub("- ", line)
    return SPACES.sub(" ", line).strip()


def page_lines(text: str) -> list[str]:
    """A page's cleaned lines; runs of blank lines become one, and none at the edges."""
    lines: list[str] = []
    for raw in text.splitlines():
        line = clean_line(raw)
        if line or (lines and lines[-1]):
            lines.append(line)
    while lines and not lines[-1]:
        lines.pop()
    return lines


def join_lines(lines: list[str]) -> str:
    """Lines back into text. A word broken at a line end ("hypo-" / "thermia") is mended
    when the next line starts in lower case; "well-" / "Known" keeps its hyphen."""
    out: list[str] = []
    for line in lines:
        if out and out[-1].endswith("-") and len(out[-1]) > 1 and line[:1].islower():
            out[-1] = out[-1][:-1] + line
        else:
            out.append(line)
    return "\n".join(out)


# --------------------------------------------------------------------- pages
def _key(line: str) -> str:
    """What makes two running lines the same: case and page numbers at either end don't count."""
    tokens = line.lower().split()
    while tokens and PAGE_TOKEN.match(tokens[0]):
        tokens.pop(0)
    while tokens and PAGE_TOKEN.match(tokens[-1]):
        tokens.pop()
    return " ".join(tokens)


def _edge_indexes(lines: list[str]) -> set[int]:
    filled = [i for i, line in enumerate(lines) if line]
    return set(filled[:EDGE]) | set(filled[-EDGE:])


def running_lines(pages: list[list[str]]) -> set[str]:
    """The keys of lines found at the edge of at least 30% of the pages (and 4 or more)."""
    counts: Counter[str] = Counter()
    for lines in pages:
        keys = {_key(lines[i]) for i in _edge_indexes(lines)}
        counts.update(key for key in keys if len(key) >= 3)
    needed = max(MIN_REPEATS, math.ceil(PAGE_SHARE * len(pages)))
    return {key for key, n in counts.items() if n >= needed}


def clean_pages(pages: list[list[str]]) -> list[str]:
    """Every page's raw lines to its clean text, with running headers, footers and page
    numbers removed. Pages are kept in order; one may come back empty (a figure page)."""
    cleaned = [page_lines("\n".join(lines)) for lines in pages]
    running = running_lines(cleaned)
    texts = []
    for lines in cleaned:
        edge = _edge_indexes(lines)
        kept = [line for i, line in enumerate(lines)
                if not (i in edge and (_key(line) in running or _key(line) == ""))]
        texts.append(join_lines(page_lines("\n".join(kept))))
    return texts


@dataclass
class CleanText:
    """A source's clean text and where each kept page starts in it."""

    text: str
    pages: list[int] = field(default_factory=list)  # page numbers kept, in order
    page_starts: list[int] = field(default_factory=list)

    @classmethod
    def from_pages(cls, texts: list[str], page_numbers: list[int]) -> "CleanText":
        pages, starts, parts, offset = [], [], [], 0
        for number, text in zip(page_numbers, texts):
            if not text:
                continue
            if parts:
                offset += 2  # the "\n\n" between pages
            pages.append(number)
            starts.append(offset)
            parts.append(text)
            offset += len(text)
        return cls("\n\n".join(parts), pages, starts)

    def page_start(self, page_number: int) -> int:
        """Where this page starts; a page that was dropped points at the next kept one."""
        i = bisect.bisect_left(self.pages, page_number)
        return self.page_starts[i] if i < len(self.pages) else len(self.text)


# --------------------------------------------------------------------- PDFs
def read_pdf(path: str | Path, page_numbers: list[int] | None = None, mode: str = "layout") -> CleanText:
    """A PDF's clean text. ``page_numbers`` are 1-based (a reader's page numbers); all pages
    when None. ``mode`` is pypdf's extraction mode: "layout" keeps words whole, "plain"
    reads two-column pages in the right order."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    numbers = page_numbers or list(range(1, len(reader.pages) + 1))
    raw = []
    for number in numbers:
        page = reader.pages[number - 1]
        text = page.extract_text(extraction_mode="layout") if mode == "layout" else page.extract_text()
        raw.append((text or "").splitlines())
    return CleanText.from_pages(clean_pages(raw), numbers)
