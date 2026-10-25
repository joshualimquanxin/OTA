"""The programmatic checks on one answer (doc 06 §3, design section 7.1)."""
import json
import pytest
from ota.eval import checks

ANSWER = {"triage": "URGENT", "steps": ["Call 999 now.", "Keep the leg still."], "warnings": ["Do NOT apply a tourniquet."],
          "citations": ["ifrc2025_s05_c03"], "evacuate": {"recommended": True, "reason": "Needs antivenom."},
          "casualty_report": None}

def test_a_plain_json_answer_parses():
    assert checks.parse_answer(json.dumps(ANSWER)) == ANSWER

def test_one_code_fence_is_forgiven_but_other_text_is_not():
    assert checks.parse_answer("```json\n" + json.dumps(ANSWER) + "\n```") == ANSWER
    assert checks.parse_answer("Here you go: " + json.dumps(ANSWER)) is None
    assert checks.parse_answer(None) is None and checks.parse_answer("") is None

@pytest.mark.parametrize("change, words", [
    ({"triage": "SEVERE"}, "triage"),
    ({"steps": "Call 999"}, "steps"),
    ({"evacuate": {"recommended": "yes", "reason": ""}}, "recommended"),
    ({"extra": 1}, "extra"),
    ({"casualty_report": {"time_of_incident": "14:05"}}, "casualty_report"),
])
def test_schema_problems_are_named(change, words):
    assert words in checks.schema_problem({**ANSWER, **change})

def test_a_missing_key_is_named():
    assert "warnings" in checks.schema_problem({k: v for k, v in ANSWER.items() if k != "warnings"})

REPORT = {"time_of_incident": "14:05", "mechanism": "fall", "injuries_or_illness": "ankle", 
          "signs": {"conscious": "alert", "breathing": "normal", "notes": ""}, "treatment_given": ["splint"],
          "location": {"description": "ridge", "lat": None, "lon": None}, "group_size": 4, "needs": "stretcher"}

def test_a_good_casualty_report_passes_and_a_bad_sign_is_named():
    assert checks.casualty_problem(REPORT) is None
    assert "conscious" in checks.casualty_problem({**REPORT, "signs": {**REPORT["signs"], "conscious": "awake"}})
    assert checks.schema_problem({**ANSWER, "casualty_report": REPORT}) is None
