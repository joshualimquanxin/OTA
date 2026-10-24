"""The list of sources the chunker cuts up: data/sources.yaml.

One entry per source, with the same ID as its row in data/DATA_CARD.md and the file name
it has in the team Drive folder's ``sources`` subfolder::

    sources:
      - id: ifrc2025
        title: International First Aid, Resuscitation and Education Guidelines 2025
        file: ifrc2025.pdf
        country: null              # or a two-letter code when the source is for one country
        pages: "111-522"           # 1-based, inclusive; several ranges "55-70, 117-194"; omit for all
        sections: bookmarks        # bookmarks | numbered | caps | none (see ota.retrieval.sections)
        topic_depth: 1             # bookmarks: the outline level that names the topic
        drop_sections: [...]       # headings whose sections are left out, with everything under them
        extraction: layout         # layout | plain (plain reads two-column pages in order)

A mistake in the file is an error that names the setting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ota import settings

SECTION_MODES = ("bookmarks", "numbered", "caps", "none")
EXTRACTION_MODES = ("layout", "plain")
KEYS = {"id", "title", "file", "country", "pages", "sections", "topic_depth", "drop_sections", "extraction"}
RANGE = re.compile(r"^(\d+)(?:-(\d*))?$")


class SourcesError(ValueError):
    """Something in sources.yaml that can't be used."""


@dataclass
class Source:
    source_id: str
    title: str
    file: str
    country: str | None = None
    pages: list[tuple[int, int | None]] | None = None  # 1-based inclusive ranges; None for all pages
    sections: str = "none"
    topic_depth: int = 1
    drop_sections: list[str] = field(default_factory=list)
    extraction: str = "layout"

    def page_numbers(self, total: int) -> list[int]:
        """The pages to read, in order, given how many the PDF has."""
        if self.pages is None:
            return list(range(1, total + 1))
        numbers: set[int] = set()
        for first, last in self.pages:
            numbers.update(range(first, min(last or total, total) + 1))
        return sorted(numbers)


def parse_pages(spec: str | int | None) -> list[tuple[int, int | None]] | None:
    """"55-70, 117-194" -> [(55, 70), (117, 194)]; "13-" -> [(13, None)]; None stays None."""
    if spec is None:
        return None
    if isinstance(spec, int):
        return [(spec, spec)]
    ranges = []
    for part in str(spec).split(","):
        match = RANGE.match(part.strip())
        if not match:
            raise SourcesError(f'pages should look like "55-70, 117-194" or "13-", not {spec!r}')
        first, last = int(match.group(1)), match.group(2)
        ranges.append((first, int(last) if last else (first if last is None else None)))
    return ranges


def _source(entry: dict, index: int) -> Source:
    name = entry.get("id", f"entry {index}") if isinstance(entry, dict) else f"entry {index}"
    if not isinstance(entry, dict):
        raise SourcesError(f"{name} should be a set of `key: value` settings")
    unknown = set(entry) - KEYS
    if unknown:
        raise SourcesError(f"unknown setting {', '.join(sorted(repr(k) for k in unknown))} for source {name}")
    for key in ("id", "title", "file"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            raise SourcesError(f"source {name} needs a {key}")
    country = entry.get("country")
    if country is not None and not (isinstance(country, str) and re.fullmatch(r"[A-Z]{2}", country)):
        raise SourcesError(f"source {name}: country is a two-letter code like NP, or left out")
    mode = entry.get("sections", "none")
    if mode not in SECTION_MODES:
        raise SourcesError(f"source {name}: sections must be one of {', '.join(SECTION_MODES)}, not {mode!r}")
    extraction = entry.get("extraction", "layout")
    if extraction not in EXTRACTION_MODES:
        raise SourcesError(f"source {name}: extraction must be layout or plain, not {extraction!r}")
    depth = entry.get("topic_depth", 1)
    if not settings.whole(depth, 0):
        raise SourcesError(f"source {name}: topic_depth is a whole number (0 for the outline's top level)")
    drops = entry.get("drop_sections", [])
    if not isinstance(drops, list) or not all(isinstance(d, str) for d in drops):
        raise SourcesError(f"source {name}: drop_sections is a list of headings")
    try:
        pages = parse_pages(entry.get("pages"))
    except SourcesError as err:
        raise SourcesError(f"source {name}: {err}") from None
    return Source(entry["id"].strip(), entry["title"].strip(), entry["file"].strip(), country, pages, mode,
                  depth, drops, extraction)


def load(path: str | Path) -> list[Source]:
    """The sources listed in the file, in order."""
    data = settings.read(path, SourcesError)
    entries = data.get("sources")
    if set(data) != {"sources"} or not isinstance(entries, list) or not entries:
        raise SourcesError(f"{path} should have one `sources:` list, one entry per source")
    found = [_source(entry, i) for i, entry in enumerate(entries, 1)]
    seen: set[str] = set()
    for source in found:
        if source.source_id in seen:
            raise SourcesError(f"source id {source.source_id} appears twice")
        seen.add(source.source_id)
    return found
