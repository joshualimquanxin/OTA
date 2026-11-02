"""search_manuals: the search as a tool (finished)."""

from __future__ import annotations

from pathlib import Path

from ota.agent import prompt

# The relevance gate (project log row 76): when even the closest piece's dense score is under this, the
# manuals have nothing on the question and the tool returns no extract at all; the model then searches once
# more with other words and, if that returns none too, says the manuals don't cover it. Shown three unrelated
# extracts instead, the v1 model invented steps and cited one of them (30 Oct). Measured on the 30 Oct index
# (1,650 pieces, heading and text embedded): 0.40 blocks 19 of 27 short queries on topics the manuals don't
# have and 22 of the teacher's 1,568 queries for covered pieces (1.4%); 0.35 blocks 11 and 0.4%, 0.45 25 and
# 3.4% (docs/SFT_V2_CHANGES.md). Re-measure after any change to the pieces or the embedding.
MIN_SCORE = 0.40


def search_pieces(chunks_file: str | Path | None, query: str, k: int = 3, country: str | None = None) -> list[dict]:
    """The tool over a given pieces file (the default one when None; the eval harness passes the run's own).

    Runs ``ota.retrieval.search.search`` and shows the model the pieces the way the training data does
    (``prompt.search_view``): chunk_id, title, section and text, without scores or offsets. Nothing at all
    when the closest piece scores under ``MIN_SCORE``; a result without scores (a fake in the tests) isn't gated.
    The closest piece can be a clinical one that ranked below the top k, so ``best_dense`` is read first (row 100).
    """
    from ota.retrieval import search as retrieval  # loads the embedding model on first use

    results = retrieval.search(query, k, country, chunks_file=chunks_file or retrieval.DEFAULT_CHUNKS)
    scores = results[0].get("scores", {}) if results else {}
    best = scores.get("best_dense", scores.get("dense"))
    if best is not None and best < MIN_SCORE:
        return []
    return prompt.search_view(results)


def search_manuals(query: str, k: int = 3, country: str | None = None) -> list[dict]:
    """Search the first-aid and survival manuals. Returns the most relevant extracts, each with a chunk_id to cite."""
    return search_pieces(None, query, k, country)
