"""Tests for the emergency cards: Darren's eight (task F5) and Not breathing (CPR), added first on 4 Nov.

Each card must:
- Have the five required keys (title, use_when, do_now, do_not, call, source).
- Have at least one do_now step and at least one do_not item.
- Have call == None (the app fills in the local number at render time).
- Name IFRC 2025 in the source field.
- Not be the placeholder EXAMPLE_CARD from demo.py.
"""

import json
import re
from pathlib import Path

import pytest

from ota.guardrails.cards import CARDS

REQUIRED_KEYS = {"title", "use_when", "do_now", "do_not", "call", "source"}

EXPECTED_TITLES = [
    "Not Breathing (CPR)",
    "Heat Illness (Heat Stroke)",
    "Dehydration",
    "Hypothermia",
    "Lightning Strike",
    "Stings and Severe Allergic Reaction (Anaphylaxis)",
    "Severe Bleeding",
    "Sprains and Suspected Fractures",
    "Head Injury",
]


def test_exactly_nine_cards():
    assert len(CARDS) == 9


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_has_all_required_keys(card):
    assert set(card) == REQUIRED_KEYS


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_has_do_now_steps(card):
    assert isinstance(card["do_now"], list) and len(card["do_now"]) >= 1


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_has_do_not_items(card):
    """Empty only where the source section has no CAUTION or "avoid" line (IFRC 2025's hyperthermia)."""
    assert isinstance(card["do_not"], list)
    assert card["do_not"] or card["title"] == "Heat Illness (Heat Stroke)"


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_call_is_none(card):
    """The app fills in the local number from emergency_contacts at render time."""
    assert card["call"] is None


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_source_names_ifrc(card):
    """IFRC 2025 for all but lightning, which it has no section for (the NWS brochure instead)."""
    assert ("IFRC" in card["source"]) != (card["title"] == "Lightning Strike")
    assert "NWS" in card["source"] or "National Weather Service" in card["source"] or "IFRC" in card["source"]


def test_card_titles_match_expected_set():
    titles = [c["title"] for c in CARDS]
    assert titles == EXPECTED_TITLES


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_renders_in_appendix_b3_layout(card):
    """The card renders with the Appendix B3 layout: heading, use_when, do_now,
    do_not, call placeholder and source."""
    from ota.app.render import card_markdown

    text = card_markdown(card, number="999")
    assert card["title"] in text
    assert "Use when" in text
    assert "Do now" in text
    assert ("Do NOT" in text) == bool(card["do_not"])
    assert "999" in text
    assert card["source"] in text


def test_cards_replace_example_card_in_ui():
    """ui.CARDS must be the real cards, not the single demo placeholder."""
    from ota.app.ui import CARDS as UI_CARDS

    assert len(UI_CARDS) == 9
    assert UI_CARDS[0]["title"] != "Snakebite"  # the placeholder's title



# --------------------------------------------------------------------- word for word (4 Nov, project log row 131)
REPO = Path(__file__).resolve().parents[1]
IFRC_TEXT = REPO / "data" / "raw" / "ifrc" / "ifrc_guidelines_2025.txt"
PIECES = REPO / "data" / "processed" / "chunks_400.jsonl"


def _plain(text: str) -> str:
    """Letters and digits only: PDF line breaks, dropped dashes, degree signs and quote marks don't count."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _sentences(line: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+", line) if part.strip()]


def _pieces(prefix: str) -> str:
    rows = (json.loads(line) for line in PIECES.read_text(encoding="utf-8").splitlines() if line.strip())
    return " ".join(row["text"] for row in rows if row["source_id"].startswith(prefix))


@pytest.mark.skipif(not (IFRC_TEXT.is_file() and PIECES.is_file()),
                    reason="the IFRC extract and the pieces file aren't in git (data/raw, data/processed)")
@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_every_sentence_on_a_card_is_in_its_source(card):
    """Each sentence is in the source's text extract or in its cut pieces (a page footer can split a sentence
    in one and not the other)."""
    if "IFRC" in card["source"]:
        texts = [IFRC_TEXT.read_text(encoding="utf-8", errors="ignore"), _pieces("ifrc2025")]
    else:
        texts = [_pieces("nws_lightning")]
    sources = [_plain(text) for text in texts]
    missing = [sentence for line in card["do_now"] + card["do_not"] for sentence in _sentences(line)
               if not any(_plain(sentence) in source for source in sources)]
    assert not missing
