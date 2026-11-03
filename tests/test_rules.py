"""The red-flag phrase matcher the pre-router and the rules baseline share."""
from ota.guardrails.rules import load_red_flags, red_flag_hits

FLAGS = [("heat illness", "seizure"), ("hypothermia", "lips blue"), ("x", "can't breathe")]


def test_matches_ignoring_case():
    assert red_flag_hits("He had a SEIZURE", FLAGS) == [("heat illness", "seizure")]


def test_a_phrase_inside_a_longer_word_is_no_hit():
    assert red_flag_hits("seizures in the past", FLAGS) == []
    assert red_flag_hits("unconsciousness", [("h", "unconscious")]) == []


def test_extra_spaces_and_hits_in_file_order():
    assert red_flag_hits("she  can't breathe, lips  blue", FLAGS) == [("hypothermia", "lips blue"), ("x", "can't breathe")]


def test_a_curly_apostrophe_matches_a_straight_one():
    assert red_flag_hits("can’t breathe", FLAGS) == [("x", "can't breathe")]


def test_a_phrase_listed_twice_is_one_hit():
    assert red_flag_hits("unconscious", [("a", "unconscious"), ("b", "Unconscious")]) == [("a", "unconscious")]


def test_the_repo_file_loads():
    flags = load_red_flags()
    assert ("heat illness", "seizure") in flags
    assert red_flag_hits("my friend had a seizure") == [("heat illness", "seizure")]


def test_no_hit():
    assert red_flag_hits("how much water for a day hike?") == []
