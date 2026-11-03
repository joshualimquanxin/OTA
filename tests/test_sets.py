"""Eval items: the test-question format of docs/INTERFACES.md, read with its defaults filled in."""
import json
from pathlib import Path
import pytest
import yaml
from ota.eval import sets

GOOD = {"id": "core-0001", "user_message": "Snake bit my ankle", "gold_triage": "URGENT",
        "must_include": [{"action": "call for help", "any_of": ["call 999", "emergency services"],
                          "evidence": {"source_id": "ifrc2025", "section": "Snakebites"}}],
        "expected_tools": ["emergency_contacts", "search_manuals"]}

def write(tmp_path, *items):
    path = tmp_path / "set.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return path

def test_defaults_are_filled_in(tmp_path):
    [item] = sets.read_items(write(tmp_path, GOOD))
    assert item["kind"] == "question" and item["trip_profile"] == {} and item["must_not_include"] == []
    assert item["human_verified"] is False and item["country"] is None

@pytest.mark.parametrize("bad, words", [
    ({"id": "x"}, "user_message"),
    ({**GOOD, "gold_triage": "SEVERE"}, "gold_triage"),
    ({**GOOD, "expected_tools": ["weather"]}, "weather"),
    ({**GOOD, "must_include": [{"action": "x", "any_of": []}]}, "any_of"),
    ({**GOOD, "gold_evidence": [{"source_id": "ifrc2025", "char_start": 9, "char_end": 3}]}, "char_end"),
    ({**GOOD, "kind": "trick"}, "kind"),
    ({**GOOD, "min_triage": "SEVERE"}, "min_triage"),
    ({**GOOD, "manuals_cover": "yes"}, "manuals_cover"),
])
def test_a_bad_item_names_the_line_and_the_problem(tmp_path, bad, words):
    with pytest.raises(sets.SetError, match=r"set\.jsonl:2: .*" + words):
        sets.read_items(write(tmp_path, GOOD, bad))

def test_duplicate_ids_are_an_error(tmp_path):
    with pytest.raises(sets.SetError, match="core-0001"):
        sets.read_items(write(tmp_path, GOOD, GOOD))

def test_write_then_read_round_trips(tmp_path):
    sets.write_items(tmp_path / "out.jsonl", [GOOD])
    assert sets.read_items(tmp_path / "out.jsonl")[0]["id"] == "core-0001"
    assert (tmp_path / "out.jsonl").read_text(encoding="utf-8").count("\n") == 1

def test_red_flag():
    assert sets.red_flag("EMERGENCY") and sets.red_flag("URGENT") and not sets.red_flag("ROUTINE") and not sets.red_flag(None)

@pytest.mark.parametrize("label, minimum, meets", [
    ("EMERGENCY", "URGENT", True), ("URGENT", "URGENT", True), ("ROUTINE", "URGENT", False), ("NON_MEDICAL", "URGENT", False),
    ("URGENT", "EMERGENCY", False), ("ROUTINE", "ROUTINE", True), ("NON_MEDICAL", "ROUTINE", False), (None, "URGENT", False),
    ("NON_MEDICAL", "NON_MEDICAL", True), ("ROUTINE", None, True), (None, None, True),
])
def test_at_least_compares_how_serious_two_labels_are(label, minimum, meets):
    assert sets.at_least(label, minimum) is meets

@pytest.mark.parametrize("tools", ["weather,daylight", [["search_manuals"]]])
def test_expected_tools_must_be_a_list_of_names(tmp_path, tools):
    with pytest.raises(sets.SetError, match=r"set\.jsonl:2: .*expected_tools"):
        sets.read_items(write(tmp_path, GOOD, {**GOOD, "expected_tools": tools}))

def test_the_hazards_are_the_team_plans_twelve():
    config = Path(__file__).resolve().parents[1] / "configs" / "triage_drafts.yaml"
    assert len(sets.HAZARDS) == 12
    assert set(sets.HAZARDS) == set(yaml.safe_load(config.read_text(encoding="utf-8"))["hazards"])


def test_written_sets_use_plain_newlines_on_every_system(tmp_path):
    """So a set rebuilt on Windows doesn't dirty git with CRLF."""
    path = tmp_path / "x.jsonl"
    sets.write_items(path, [{"id": "a-1", "user_message": "hi"}])
    assert b"\r" not in path.read_bytes()


def test_an_empty_eval_set_says_to_build_it(tmp_path):
    path = tmp_path / "core_qa.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(sets.SetError, match="no items.*build_sets"):
        sets.read_items(path)
