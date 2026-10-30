"""Tests for the eight emergency cards (task F5).

Each card must:
- Have the five required keys (title, use_when, do_now, do_not, call, source).
- Have at least one do_now step and at least one do_not item.
- Have call == None (the app fills in the local number at render time).
- Name IFRC 2025 in the source field.
- Not be the placeholder EXAMPLE_CARD from demo.py.
"""

import pytest

from ota.guardrails.cards import CARDS

REQUIRED_KEYS = {"title", "use_when", "do_now", "do_not", "call", "source"}

EXPECTED_TITLES = [
    "Heat Illness (Heat Stroke)",
    "Dehydration",
    "Hypothermia",
    "Lightning Strike",
    "Stings and Severe Allergic Reaction (Anaphylaxis)",
    "Severe Bleeding",
    "Sprains and Suspected Fractures",
    "Head Injury",
]


def test_exactly_eight_cards():
    assert len(CARDS) == 8


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_has_all_required_keys(card):
    assert set(card) == REQUIRED_KEYS


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_has_do_now_steps(card):
    assert isinstance(card["do_now"], list) and len(card["do_now"]) >= 1


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_has_do_not_items(card):
    assert isinstance(card["do_not"], list) and len(card["do_not"]) >= 1


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_call_is_none(card):
    """The app fills in the local number from emergency_contacts at render time."""
    assert card["call"] is None


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c["title"])
def test_card_source_names_ifrc(card):
    assert "IFRC" in card["source"]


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
    assert "Do NOT" in text
    assert "999" in text
    assert "IFRC" in text


def test_cards_replace_example_card_in_ui():
    """ui.CARDS must be the real 8 cards, not the single demo placeholder."""
    from ota.app.ui import CARDS as UI_CARDS

    assert len(UI_CARDS) == 8
    assert UI_CARDS[0]["title"] != "Snakebite"  # the placeholder's title

