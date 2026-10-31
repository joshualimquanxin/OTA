"""Cutting a source into search pieces (docs/INTERFACES.md, "Search piece")."""
import json
from collections import Counter
from pathlib import Path

import pytest

from ota.retrieval import chunk
from ota.retrieval.sections import Section
from ota.training import make_sft_data

REPO = Path(__file__).resolve().parents[1]
IFRC = REPO / "data" / "raw" / "ifrc" / "ifrc_guidelines_2025.pdf"


def words(text: str) -> int:
    """Stands in for the tokenizer: one token per word."""
    return len(text.split())


def sentence(n: int) -> str:
    return f"Sentence number {n} says something useful about first aid."


# --------------------------------------------------------------------- dropping sections
def test_dropped_sections_leave_the_text_and_the_rest_moves_up():
    text = "Snakebites\nKeep still.\nEducation\nTeach it.\nCAUTION\nNo tourniquet."
    found = [Section(0, 23, "Snakebites"), Section(23, 43, "Snakebites", "Education", drop=True),
             Section(43, len(text), "Snakebites", "CAUTION")]
    kept_text, kept = chunk.kept_text(text, found)
    assert kept_text == "Snakebites\nKeep still.\nCAUTION\nNo tourniquet."
    assert [s.label for s in kept] == ["Snakebites", "Snakebites: CAUTION"]
    assert kept_text[kept[1].start:kept[1].end] == "CAUTION\nNo tourniquet."
    assert kept[0].end == kept[1].start and kept[-1].end == len(kept_text)


# --------------------------------------------------------------------- pieces
SOURCE = {"source_id": "ifrc2025", "title": "IFRC Guidelines 2025", "country": None}


def test_a_short_section_is_one_piece_in_the_shared_format():
    text = "Snakebites\nKeep still.\nCAUTION\nNo tourniquet."
    found = [Section(0, 23, "Snakebites"), Section(23, len(text), "Snakebites", "CAUTION")]
    pieces = chunk.pieces(text, found, size=400, count_tokens=words, **SOURCE)
    assert [p["chunk_id"] for p in pieces] == ["ifrc2025_s01_c01", "ifrc2025_s02_c01"]
    assert pieces[1] == {"chunk_id": "ifrc2025_s02_c01", "source_id": "ifrc2025", "title": "IFRC Guidelines 2025",
                         "section": "Snakebites: CAUTION", "char_start": 23, "char_end": len(text), "country": None,
                         "text": "CAUTION\nNo tourniquet."}
    assert set(pieces[0]) == {"chunk_id", "source_id", "title", "section", "char_start", "char_end", "country", "text"}


def test_a_piece_is_exactly_the_text_between_its_offsets():
    text = "Hypothermia\n\n" + "\n\n".join(sentence(n) for n in range(30))
    pieces = chunk.pieces(text, [Section(0, len(text), "Hypothermia")], size=40, count_tokens=words, **SOURCE)
    for piece in pieces:
        assert piece["text"] == text[piece["char_start"]:piece["char_end"]]
        assert piece["text"] == piece["text"].strip()


def test_pieces_keep_to_the_token_budget_and_overlap_by_a_sentence():
    text = "Hypothermia\n\n" + "\n\n".join(sentence(n) for n in range(30))
    pieces = chunk.pieces(text, [Section(0, len(text), "Hypothermia")], size=40, count_tokens=words, **SOURCE)
    assert len(pieces) > 3
    assert all(words(p["text"]) <= 40 for p in pieces)
    for earlier, later in zip(pieces, pieces[1:]):
        last_sentence = earlier["text"].split("\n\n")[-1]
        assert later["text"].startswith(last_sentence)  # the overlap
        assert later["char_start"] < earlier["char_end"]
    assert all(sentence(n) in "".join(p["text"] for p in pieces) for n in range(30))  # nothing lost


def test_whole_paragraphs_are_kept_together_when_they_fit():
    paragraphs = [" ".join(sentence(n) for n in range(k, k + 3)) for k in range(0, 12, 3)]  # 4 paragraphs, 27 words
    text = "\n\n".join(paragraphs)
    pieces = chunk.pieces(text, [Section(0, len(text), "Topic")], size=60, count_tokens=words, **SOURCE)
    assert [p["text"] for p in pieces][:1] == ["\n\n".join(paragraphs[:2])]
    assert all(p["text"].startswith("Sentence number") for p in pieces)  # starts at a paragraph or sentence


def test_a_paragraph_longer_than_the_budget_is_split_at_sentences():
    text = " ".join(sentence(n) for n in range(20))  # one 180-word paragraph
    pieces = chunk.pieces(text, [Section(0, len(text), "Topic")], size=30, count_tokens=words, **SOURCE)
    assert len(pieces) >= 6
    assert all(words(p["text"]) <= 30 for p in pieces)
    assert all(p["text"].startswith("Sentence number") for p in pieces)


def test_a_sentence_longer_than_the_budget_is_split_at_words():
    text = " ".join(f"word{n}" for n in range(100))  # no punctuation at all
    pieces = chunk.pieces(text, [Section(0, len(text), "Topic")], size=30, count_tokens=words, **SOURCE)
    assert len(pieces) >= 4
    assert all(words(p["text"]) <= 30 for p in pieces)
    assert "word99" in pieces[-1]["text"]


def test_a_piece_never_crosses_a_section_and_empty_sections_give_none():
    text = "Snakebites\nKeep still.\nCAUTION\nNo tourniquet."
    found = [Section(0, 23, "Snakebites"), Section(23, 23, "Snakebites", "Local adaptations"),
             Section(23, len(text), "Snakebites", "CAUTION")]
    pieces = chunk.pieces(text, found, size=400, count_tokens=words, **SOURCE)
    assert [p["section"] for p in pieces] == ["Snakebites", "Snakebites: CAUTION"]


def test_a_section_without_a_label_is_named_after_the_source():
    text = "Some preamble before the first heading."
    pieces = chunk.pieces(text, [Section(0, len(text), "")], size=400, count_tokens=words, **SOURCE)
    assert pieces[0]["section"] == "IFRC Guidelines 2025"


def test_the_country_travels_with_every_piece():
    text = "First aid for bites.\nKeep still."
    pieces = chunk.pieces(text, [Section(0, len(text), "First aid")], size=400, count_tokens=words,
                          source_id="np_snakebite_2019", title="Nepal 2019", country="NP")
    assert pieces[0]["country"] == "NP" and pieces[0]["chunk_id"] == "np_snakebite_2019_s01_c01"


# --------------------------------------------------------------------- pieces not worth searching (project log row 74)
def test_a_piece_that_is_only_its_sections_heading_is_dropped():
    """IFRC's topic bookmarks and its "Chain of survival behaviours" bookmarks have no text of their own, so
    121 pieces of the 29 Oct cut were just their heading. A search that returns one tells the model nothing,
    and the teacher wrote 218 training answers from such a piece out of its own head (30 Oct)."""
    intro = "Introduction\nHypothermia is a drop in core temperature below 35°C.\n"
    text = "Hypothermia\n" + intro + "Chain of survival behaviours\n"
    found = [Section(0, 12, "Hypothermia"), Section(12, 12 + len(intro), "Hypothermia", "Introduction"),
             Section(12 + len(intro), len(text), "Hypothermia", "Chain of survival behaviours")]
    dropped = Counter()
    pieces = chunk.pieces(text, found, size=400, count_tokens=words, dropped=dropped, **SOURCE)
    assert [(p["chunk_id"], p["section"]) for p in pieces] == [("ifrc2025_s02_c01", "Hypothermia: Introduction")]
    assert dropped == {"only the heading": 2}


@pytest.mark.parametrize("text, section, problem", [
    ("Hypothermia", Section(0, 11, "Hypothermia"), "only the heading"),
    ("2.1 ELAPIDAE FAMILY", Section(0, 19, "Snakes of medical importance", "Elapidae family"), "only the heading"),
    ("Chain of survival behaviours", Section(0, 28, "Acute grief", "Chain of survival behaviours"), "only the heading"),
    ("Key action\n\nHelp people feel calm.", Section(0, 33, "Anxiety and panic", "Key action"), None),
    ("MEASURING DISTANCES 7-77. There are different ways of measuring.", Section(0, 64, "Movement", "Measuring distances"), None),
])
def test_what_counts_as_only_the_heading(text, section, problem):
    assert chunk.piece_problem(text, section) == problem


def test_a_piece_that_is_a_reference_list_is_dropped():
    """The WMS papers' and the CDC pages' bibliographies: 186 pieces of the 29 Oct cut were lists of
    citations, which the search can return instead of the guidance they cite (it did, for "heat stress")."""
    body = "Keep the person still and warm them slowly (Smith et al., 1987)."
    refs = ("12. Smith J, Lee K. Rewarming the hypothermic patient. J Trauma. 1987;27(10):1107-12. "
            "13. Brown A, et al. Field treatment of frostbite. Wilderness Environ Med. 2015;26(2):123-30. "
            "14. Hackett PH, Roach RC. (2004). High altitude cerebral edema. High Alt Med Biol, 5(2), 136-146.")
    text = f"Hypothermia\n{body}\n{refs}"
    found = [Section(0, 12 + len(body), "Hypothermia"), Section(12 + len(body), len(text), "Hypothermia", "References")]
    dropped = Counter()
    pieces = chunk.pieces(text, found, size=400, count_tokens=words, dropped=dropped, **SOURCE)
    assert [p["section"] for p in pieces] == ["Hypothermia"]  # the body, with its one citation, stays
    assert dropped == {"a reference list": 1}


# --------------------------------------------------------------------- files
def test_the_outputs_are_read_back_by_the_training_data_generator(tmp_path):
    text = "Snakebites\nKeep still.\nCAUTION\nNo tourniquet."
    found = [Section(0, 23, "Snakebites"), Section(23, len(text), "Snakebites", "CAUTION")]
    by_size = {200: chunk.pieces(text, found, size=200, count_tokens=words, **SOURCE),
               400: chunk.pieces(text, found, size=400, count_tokens=words, **SOURCE)}
    chunk.write_outputs(tmp_path, {"ifrc2025": text}, by_size)
    assert (tmp_path / "ifrc2025.txt").read_text(encoding="utf-8") == text
    pieces = make_sft_data.read_chunks([str(tmp_path / "chunks_400.jsonl")])
    assert [p["chunk_id"] for p in pieces] == ["ifrc2025_s01_c01", "ifrc2025_s02_c01"]
    assert text[pieces[1]["char_start"]:pieces[1]["char_end"]] == pieces[1]["text"]
    assert len((tmp_path / "chunks_200.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_running_one_source_again_replaces_only_its_own_pieces(tmp_path):
    text = "Snakebites\nKeep still."
    ifrc = chunk.pieces(text, [Section(0, len(text), "Snakebites")], size=400, count_tokens=words, **SOURCE)
    nepal = chunk.pieces(text, [Section(0, len(text), "Bites")], size=400, count_tokens=words,
                         source_id="np_snakebite_2019", title="Nepal 2019", country="NP")
    chunk.write_outputs(tmp_path, {"ifrc2025": text}, {400: ifrc})
    chunk.write_outputs(tmp_path, {"np_snakebite_2019": text}, {400: nepal})
    chunk.write_outputs(tmp_path, {"ifrc2025": text}, {400: ifrc})  # again: no duplicates
    ids = [json.loads(line)["chunk_id"] for line in (tmp_path / "chunks_400.jsonl").read_text(encoding="utf-8").splitlines()]
    assert ids == ["ifrc2025_s01_c01", "np_snakebite_2019_s01_c01"]


# --------------------------------------------------------------------- the command, on a real PDF
@pytest.mark.skipif(not IFRC.exists(), reason="the IFRC 2025 PDF isn't in data/raw on this machine")
def test_the_command_cuts_the_snakebite_pages_of_the_ifrc_guidelines(tmp_path, tiny_tokenizer):
    sources = tmp_path / "sources.yaml"
    sources.write_text(f"""
sources:
  - id: ifrc2025
    title: IFRC Guidelines 2025
    file: {IFRC.name}
    pages: "340-345"
    sections: bookmarks
    drop_sections: [Education considerations, Scientific foundation]
""", encoding="utf-8")
    out = tmp_path / "processed"
    code = chunk.main(["--sources", str(sources), "--raw", str(IFRC.parent), "--out", str(out),
                       "--sizes", "200", "400", "--tokenizer", str(tiny_tokenizer_dir(tiny_tokenizer, tmp_path))])
    assert code == 0
    text = (out / "ifrc2025.txt").read_text(encoding="utf-8")
    assert "Help the person keep as still as possible" in text
    assert "Systematic reviews" not in text and "Facilitation tips" not in text
    pieces = [json.loads(line) for line in (out / "chunks_400.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = next(p for p in pieces if p["section"] == "Snakebites: First aid steps")
    assert steps["text"].startswith("First aid steps\n1. Ensure the area is safe")
    assert all(text[p["char_start"]:p["char_end"]] == p["text"] for p in pieces)
    assert {p["section"].split(":")[0] for p in pieces} == {"Snakebites"}


def tiny_tokenizer_dir(tokenizer, tmp_path):
    path = tmp_path / "tokenizer"
    tokenizer.save_pretrained(path)
    return path
