"""The search over the pieces (team plan S3; result format in docs/INTERFACES.md)."""
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pytest

from ota.agent import prompt
from ota.retrieval import search

REPO = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    """Stands in for all-MiniLM: a hashed bag of words, so texts sharing words are close."""

    name = "fake-bag-of-words"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        rows = []
        for text in texts:
            row = np.zeros(4096)
            for word in text.lower().split():
                row[zlib.crc32(word.strip(".,!?;:").encode()) % 4096] += 1
            rows.append(row / (np.linalg.norm(row) or 1))
        return np.array(rows, dtype=np.float32)


class FakeReranker:
    """Stands in for the cross-encoder: scores a (question, text) pair by shared words."""

    name = "fake-reranker"

    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]


def piece(chunk_id, section, text, country=None, source_id="ifrc2025"):
    return {"chunk_id": chunk_id, "source_id": source_id, "title": "IFRC 2025", "section": section,
            "char_start": 0, "char_end": len(text), "country": country, "text": text}


CHUNKS = [
    piece("ifrc_snake", "Snakebites: First aid steps", "Snake bite: help the person keep still and remove jewellery."),
    piece("ifrc_hypo", "Hypothermia: First aid steps", "Shivering person: remove wet clothes and warm them slowly."),
    piece("atp_water", "Water: Hydration considerations", "Drink water often; treat all surface water before drinking.",
          source_id="atp3-50-21"),
    piece("np_snake", "Management: First aid treatment", "Snake bite in Nepal: do not apply a tourniquet.", country="NP",
          source_id="np_snakebite_2019"),
    piece("my_snake", "First aid: Snakebite", "Snake bite in Malaysia: immobilise the limb.", country="MY",
          source_id="my_snakebite_2017"),
    piece("nws_light", "Lightning Safety", "When thunder roars go indoors; no place outside is safe.", source_id="nws_lightning"),
]


@pytest.fixture
def index():
    return search.Index(CHUNKS, FakeEmbedder())


# --------------------------------------------------------------------- the finished example: meaning search
def test_dense_search_returns_the_closest_pieces_in_the_shared_format(index):
    results = index.search("snake bit my ankle, help the person keep still", k=2)
    assert [r["chunk_id"] for r in results][0] == "ifrc_snake"
    assert len(results) == 2
    assert set(results[0]) == {"chunk_id", "source_id", "title", "section", "char_start", "char_end", "country", "text", "scores"}
    assert set(results[0]["scores"]) == {"dense"} and isinstance(results[0]["scores"]["dense"], float)
    assert results[0]["scores"]["dense"] >= results[1]["scores"]["dense"]


def test_the_models_load_on_the_device_they_are_given(monkeypatch):
    import sentence_transformers

    seen = []
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda name, device=None: seen.append(device))
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", lambda name, device=None: seen.append(device))
    search.Embedder("any", device="cpu")
    search.Reranker("any", device="cpu")
    search.Embedder("any")
    assert seen == ["cpu", "cpu", None]


def test_without_a_country_only_pieces_that_apply_anywhere_are_searched(index):
    results = index.search("snake bite", k=10)
    assert {r["country"] for r in results} == {None}
    assert len(results) == 4


def test_with_a_country_its_own_pieces_join_the_search_and_other_countries_stay_out(index):
    ids = {r["chunk_id"] for r in index.search("snake bite", k=10, country="NP")}
    assert "np_snake" in ids and "my_snake" not in ids and "ifrc_snake" in ids


def test_the_section_heading_counts_in_the_meaning_search(index):
    """A piece's heading says what it is about ("Hypothermia: First aid steps") even when its text never
    uses the word. Embedding heading and text together found IFRC's first-aid steps in the top 3 for 27 of
    50 topics instead of 12 (30 Oct; project log row 75)."""
    assert index.search("hypothermia", k=1)[0]["chunk_id"] == "ifrc_hypo"


def test_results_feed_the_search_manuals_tool_view(index):
    view = prompt.search_view(index.search("thunder", k=1))
    assert view == [{"chunk_id": "nws_light", "title": "IFRC 2025", "section": "Lightning Safety",
                     "text": "When thunder roars go indoors; no place outside is safe."}]


def test_an_unknown_method_is_an_error_that_names_the_methods(index):
    with pytest.raises(ValueError, match="bm25, dense, hybrid, rerank"):
        index.search("snake", method="magic")


# --------------------------------------------------------------------- the saved index
def write_chunks(path, chunks):
    path.write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")


def test_embeddings_are_saved_and_reused_until_the_pieces_change(tmp_path):
    chunks_file = tmp_path / "chunks_400.jsonl"
    write_chunks(chunks_file, CHUNKS)
    embedder = FakeEmbedder()
    first = search.Index.build(chunks_file, embedder, index_dir=tmp_path / "index")
    second = search.Index.build(chunks_file, embedder, index_dir=tmp_path / "index")
    assert embedder.calls == 1
    assert np.array_equal(first.embeddings, second.embeddings)
    assert any(p.suffix == ".npz" for p in (tmp_path / "index").iterdir())

    write_chunks(chunks_file, CHUNKS + [piece("new", "Burns: First aid steps", "Cool the burn with running water.")])
    third = search.Index.build(chunks_file, embedder, index_dir=tmp_path / "index")
    assert embedder.calls == 2 and len(third.chunks) == 7


def test_a_saved_index_of_the_old_text_only_form_is_built_again(tmp_path):
    chunks_file = tmp_path / "chunks_400.jsonl"
    write_chunks(chunks_file, CHUNKS)
    embedder = FakeEmbedder()
    search.Index.build(chunks_file, embedder, index_dir=tmp_path / "index")
    [meta] = (tmp_path / "index").glob("*.json")
    about = json.loads(meta.read_text(encoding="utf-8"))
    about.pop("embedded", None)  # an index saved before 30 Oct embedded the text alone
    meta.write_text(json.dumps(about), encoding="utf-8")
    search.Index.build(chunks_file, embedder, index_dir=tmp_path / "index")
    assert embedder.calls == 2


def test_the_search_function_uses_the_default_pieces_and_model(tmp_path, monkeypatch):
    chunks_file = tmp_path / "chunks_400.jsonl"
    write_chunks(chunks_file, CHUNKS)
    monkeypatch.setattr(search, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(search, "load_embedder", lambda name: FakeEmbedder())
    search.load_index.cache_clear()
    results = search.search("warm a shivering person", k=1, chunks_file=chunks_file)
    assert results[0]["chunk_id"] == "ifrc_hypo"


def test_results_print_one_line_per_piece(index):
    text = search.format_results(index.search("thunder", k=1))
    assert "nws_light" in text and "Lightning Safety" in text and "dense=" in text


# --------------------------------------------------------------------- S3 (Xavier): the three other methods
def test_bm25_ranks_the_piece_with_the_exact_words_first(index):
    results = index.search("tourniquet", k=2, country="NP", method="bm25")
    assert results[0]["chunk_id"] == "np_snake"
    assert set(results[0]["scores"]) == {"bm25"}


def test_hybrid_search_merges_both_rankings(index):
    results = index.search("snake bite keep still", k=3, method="hybrid")
    assert results[0]["chunk_id"] == "ifrc_snake"
    assert set(results[0]["scores"]) == {"bm25", "dense", "rrf_rank"}
    assert [r["scores"]["rrf_rank"] for r in results] == [1, 2, 3]


def test_fusion_adds_one_over_60_plus_rank_and_breaks_ties_by_index(index):
    assert index.fused_ranks([0, 2, 1], [3, 4, 1]) == [1, 0, 3, 2, 4]
    assert index.fused_ranks([0, 0, 1]) == [0, 1]


def test_reranking_scores_each_piece_against_the_question():
    index = search.Index(CHUNKS, FakeEmbedder(), reranker=FakeReranker())
    results = index.search("snake bite keep still", k=2, method="rerank")
    assert results[0]["chunk_id"] == "ifrc_snake"
    assert {"bm25", "dense", "rrf_rank", "rerank"} <= set(results[0]["scores"])
    assert results[0]["scores"]["rerank"] >= results[1]["scores"]["rerank"]


# --------------------------------------------------------------------- with the real model, when it is on this machine
def minilm_cached() -> bool:
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return (cache / "models--sentence-transformers--all-MiniLM-L6-v2").is_dir()


@pytest.mark.skipif(not minilm_cached(), reason="all-MiniLM-L6-v2 isn't in this machine's Hugging Face cache")
def test_the_real_embedding_model_finds_the_snakebite_piece():
    index = search.Index(CHUNKS, search.load_embedder(search.EMBEDDING_MODEL))
    results = index.search("a snake bit my friend on the ankle, what do we do?", k=1)
    assert results[0]["chunk_id"] == "ifrc_snake"


# --------------------------------------------------------------------- S3 (Xavier): 5 questions that find the right piece
# One row each: the question, the country (or None), and the start of the section the right piece is in.
# They run on the real pieces and the real model, so they are skipped on a machine without them.
REAL_QUESTIONS = [
    ("snake bit my ankle 10 minutes ago, what do I do", "MY", "Snakebites"),
    ("how do I look after a blister on my heel", None, "Friction blisters"),
    ("we are lost and it is getting dark, should we stay put or keep walking", None,
     "Movement and Navigation: Decision to stay or move"),
    ("how much water should four of us carry for a six hour hike", None,
     "Water: Hydration considerations"),
    ("someone has heatstroke and is confused after hiking in the sun, how do we cool them", None,
     "Hyperthermia"),
]
REAL_CHUNKS = REPO / "data" / "processed" / "chunks_400.jsonl"


@pytest.mark.skipif(not (REAL_CHUNKS.exists() and minilm_cached()), reason="needs data/processed/chunks_400.jsonl and the model")
@pytest.mark.parametrize("method", ["dense", "hybrid"])
@pytest.mark.parametrize("question, country, section", REAL_QUESTIONS)
def test_the_real_index_finds_the_right_piece(question, country, section, method):
    results = search.search(question, k=3, country=country, method=method, chunks_file=REAL_CHUNKS)
    assert any(r["section"].startswith(section) for r in results), [r["section"] for r in results]
