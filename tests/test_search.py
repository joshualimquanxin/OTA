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


# --------------------------------------------------------------------- the assistant's search (project log row 100)
class FixedQuestion:
    """Stands in for all-MiniLM: every question is the first axis, so a piece's dense score is its first number."""

    name = "fixed-question"

    def encode(self, texts):
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def scored_index(*rows):
    """An index over (piece, dense score) pairs."""
    chunks = [row[0] for row in rows]
    return search.Index(chunks, FixedQuestion(), np.array([[row[1], 0.0] for row in rows], dtype=np.float32))


HEAT_INTRO = piece("heat_intro", "Hyperthermia: Introduction", "Heat illness happens when the body overheats.")
HEAT_STEPS = piece("heat_steps", "Hyperthermia: First aid steps", "Cool the person in cold water.")
HEAT_STEPS_2 = piece("heat_steps_2", "Hyperthermia: First aid steps", "Keep cooling until they recover.")
COLD_INTRO = piece("cold_intro", "Hypothermia: Introduction", "The body loses heat faster than it makes it.")
COLD_STEPS = piece("cold_steps", "Hypothermia: First aid steps", "Remove wet clothes and warm them.")
WMS_HEAT = piece("wms_heat", "Heat stroke: Field treatment", "Clinical recommendations on cooling.", source_id="wms_heat_2024")
ATP_MAP = piece("atp_map", "Navigation: Reading a map", "Orient the map to the ground.", source_id="atp3-50-21")


def ids(results):
    return [result["chunk_id"] for result in results]


def test_the_assistant_search_adds_the_first_steps_piece_of_the_topic_it_landed_on():
    index = scored_index((HEAT_INTRO, 0.7), (ATP_MAP, 0.6), (HEAT_STEPS, 0.1), (HEAT_STEPS_2, 0.1))
    assert ids(index.search("heat", k=2, method="steps")) == ["heat_intro", "atp_map", "heat_steps"]


def test_the_assistant_search_adds_nothing_when_no_topic_found_has_steps():
    index = scored_index((ATP_MAP, 0.7), (HEAT_STEPS, 0.1))
    assert ids(index.search("map", k=1, method="steps")) == ["atp_map"]


def test_the_assistant_search_moves_on_to_the_next_topic_when_the_steps_are_already_there():
    index = scored_index((HEAT_STEPS, 0.8), (COLD_INTRO, 0.7), (COLD_STEPS, 0.1))
    assert ids(index.search("heat", k=2, method="steps")) == ["heat_steps", "cold_intro", "cold_steps"]


def test_the_assistant_search_ranks_clinical_sources_a_little_lower():
    index = scored_index((WMS_HEAT, 0.60), (HEAT_INTRO, 0.55), (ATP_MAP, 0.50))
    assert ids(index.search("heat", k=2, method="steps")) == ["heat_intro", "wms_heat"]
    assert ids(index.search("heat", k=2, method="dense")) == ["wms_heat", "heat_intro"]  # E4's method doesn't change


def test_the_assistant_search_shows_a_clinical_piece_that_stays_close_enough():
    index = scored_index((WMS_HEAT, 0.60), (HEAT_INTRO, 0.51))
    assert ids(index.search("heat", k=1, method="steps")) == ["wms_heat"]


def test_the_assistant_search_keeps_the_true_scores_and_the_closest_one():
    """The relevance gate reads ``best_dense``: a clinical piece can be the closest and still rank out of the top k."""
    index = scored_index((WMS_HEAT, 0.42), (HEAT_INTRO, 0.36))
    [result] = index.search("heat", k=1, method="steps")
    assert result["chunk_id"] == "heat_intro"
    assert result["scores"] == {"dense": pytest.approx(0.36), "best_dense": pytest.approx(0.42)}


def test_the_assistant_search_keeps_to_the_country():
    nepal = piece("np_only", "Hyperthermia: Local advice", "Local advice.", country="NP", source_id="fcdo_np")
    index = scored_index((nepal, 0.9), (HEAT_INTRO, 0.5))
    [result] = index.search("heat", k=1, method="steps")
    assert result["chunk_id"] == "heat_intro" and result["scores"]["best_dense"] == pytest.approx(0.5)


def test_the_search_function_is_the_assistants_search(tmp_path, monkeypatch):
    chunks_file = tmp_path / "chunks_400.jsonl"
    write_chunks(chunks_file, CHUNKS)
    monkeypatch.setattr(search, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(search, "load_embedder", lambda name: FakeEmbedder())
    search.load_index.cache_clear()
    assert "best_dense" in search.search("warm a shivering person", k=1, chunks_file=chunks_file)[0]["scores"]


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


def test_the_laptop_keeps_sentence_transformers_unless_told(monkeypatch):
    monkeypatch.delenv("OTA_EMBEDDER", raising=False)
    monkeypatch.setattr(search, "Embedder", lambda name: ("sentence-transformers", name))
    monkeypatch.setattr(search, "PlainEmbedder", lambda name: ("plain", name))
    assert search.load_embedder("m") == ("sentence-transformers", "m")


def test_the_phone_asks_for_the_plain_embedder(monkeypatch):
    monkeypatch.setenv("OTA_EMBEDDER", "plain")
    monkeypatch.setattr(search, "Embedder", lambda name: ("sentence-transformers", name))
    monkeypatch.setattr(search, "PlainEmbedder", lambda name: ("plain", name))
    assert search.load_embedder("m") == ("plain", "m")


@pytest.fixture
def plain_embedder():
    """The plain embedder, with PyTorch's thread count put back afterwards: it sets one thread for the process."""
    import torch

    threads = torch.get_num_threads()
    yield search.PlainEmbedder()
    torch.set_num_threads(threads)


@pytest.mark.skipif(not minilm_cached(), reason="all-MiniLM-L6-v2 isn't in this machine's Hugging Face cache")
def test_the_plain_embedder_gives_the_same_vectors(plain_embedder):
    """The saved index was made with sentence-transformers, so the phone's questions must land in the same space:
    a short phrase, and a message long enough to be cut at 256 word-pieces."""
    texts = ["snake bite", "My friend is shivering hard and slurring his words at 3,000 m in Nepal. " * 30]
    expected = search.Embedder(device="cpu").encode(texts)
    found = plain_embedder.encode(texts)
    assert found.dtype == np.float32 and found.shape == (2, 384)
    assert np.abs(found - expected).max() < 1e-5


@pytest.mark.skipif(not minilm_cached(), reason="all-MiniLM-L6-v2 isn't in this machine's Hugging Face cache")
def test_the_plain_embedder_avoids_the_setup_that_gave_random_vectors_on_the_phone(plain_embedder):
    """PyTorch 2.15 in Termux gave a different vector each run with sdpa attention on 8 threads (project log row 102)."""
    import torch

    assert plain_embedder.model.config._attn_implementation == "eager"
    assert torch.get_num_threads() == 1 and not plain_embedder.model.training


@pytest.mark.skipif(not minilm_cached(), reason="all-MiniLM-L6-v2 isn't in this machine's Hugging Face cache")
def test_the_plain_embedder_embeds_64_texts_at_a_time(plain_embedder, monkeypatch):
    """Building an index embeds every piece. All 1,650 at once took several GB on the phone and Android closed
    Termux (debug log, 3 Nov), so they go 64 at a time, as the laptop's embedder does, with the same vectors."""
    texts = ["snake bite", "My friend is shivering hard and slurring his words at 3,000 m in Nepal. " * 30]
    texts += [f"step {i}: move the person to shade and cool them with water" for i in range(128)]
    sizes = []
    forward = plain_embedder.model.forward
    monkeypatch.setattr(plain_embedder.model, "forward", lambda **batch: sizes.append(len(batch["input_ids"])) or forward(**batch))
    found = plain_embedder.encode(texts)
    assert sizes == [64, 64, 2]
    alone = np.concatenate([plain_embedder.encode([text]) for text in texts])
    assert found.dtype == np.float32 and found.shape == (130, 384)
    assert np.abs(found - alone).max() < 1e-5


@pytest.mark.skipif(not minilm_cached(), reason="all-MiniLM-L6-v2 isn't in this machine's Hugging Face cache")
def test_the_plain_embedder_finds_the_saved_index(plain_embedder):
    """The name goes into the saved index's file name, so the phone reuses the laptop's embeddings."""
    assert plain_embedder.name == search.EMBEDDING_MODEL


@pytest.mark.skipif(not (REAL_CHUNKS.exists() and minilm_cached()), reason="needs data/processed/chunks_400.jsonl and the model")
@pytest.mark.parametrize("method", ["dense", "hybrid"])
@pytest.mark.parametrize("question, country, section", REAL_QUESTIONS)
def test_the_real_index_finds_the_right_piece(question, country, section, method):
    results = search.search(question, k=3, country=country, method=method, chunks_file=REAL_CHUNKS)
    assert any(r["section"].startswith(section) for r in results), [r["section"] for r in results]
