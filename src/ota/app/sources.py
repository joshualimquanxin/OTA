"""The title and section of each cited piece, so an answer's sources read as names, not chunk ids."""

from __future__ import annotations

import functools
from pathlib import Path

from ota.retrieval.search import DEFAULT_CHUNKS, read_pieces


@functools.lru_cache(maxsize=2)
def _sections(path: str) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    return {piece["chunk_id"]: {"title": piece["title"], "section": piece["section"]} for piece in read_pieces(path)}


def lookup(chunk_ids: list[str], path: str | Path = DEFAULT_CHUNKS) -> dict[str, dict]:
    """``{chunk_id: {"title", "section"}}`` for the ids found in the pieces file the search uses.
    An id that isn't there (or no pieces file on this laptop) is left out, and the answer shows it as it is."""
    sections = _sections(str(path))
    return {chunk_id: sections[chunk_id] for chunk_id in chunk_ids if chunk_id in sections}
