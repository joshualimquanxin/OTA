"""search_manuals: the search as a tool (finished)."""

from __future__ import annotations

from ota.agent import prompt


def search_manuals(query: str, k: int = 3, country: str | None = None) -> list[dict]:
    """Search the first-aid and survival manuals. Returns the most relevant extracts, each with a chunk_id to cite.

    Runs ``ota.retrieval.search.search`` and shows the model the pieces the way the training
    data does (``prompt.search_view``): chunk_id, title, section and text, without scores or offsets.
    """
    from ota.retrieval import search as retrieval  # loads the embedding model on first use

    return prompt.search_view(retrieval.search(query, k, country))
