"""The triage classifier's laptop report: baselines, paired differences, leakage, errors and the phone check."""
import csv
import json

import numpy as np
import pytest

from ota.agent.prompt import LABELS
from ota.eval import router_report as rr

E, U, R, N = LABELS


def test_majority_label_comes_from_the_training_messages():
    items = [{"gold_triage": label} for label in [N, N, U, E]]
    assert rr.majority_label(items) == N


def test_rules_only_escalate_or_say_nothing():
    assert rr.rules_labels(["he had a seizure", "how much water"]) == ["URGENT", None]


def test_a_run_folder_with_a_missing_answer_counts_it_as_no_label(tmp_path):
    (tmp_path / "outputs.jsonl").write_text(
        json.dumps({"item_id": "a", "triage": "URGENT"}) + "\n" + json.dumps({"item_id": "b", "triage": None}) + "\n",
        encoding="utf-8")
    assert rr.run_labels(tmp_path, ["a", "b", "c"]) == ["URGENT", None, None]


def test_tfidf_baseline_learns_something():
    texts = ["snake bite", "snake bit me", "how much water", "water for a hike"]
    labels = [U, U, N, N]
    assert rr.tfidf_labels(texts, labels, ["a snake bite", "water please"]) == [U, N]


def test_paired_differences_are_shipped_minus_baseline():
    gold = [E, E, U, U, R, N]
    shipped = [E, E, U, U, R, N]
    baseline = [E, R, U, N, R, E]
    paired = rr.paired(gold, shipped, baseline, resamples=200)
    assert paired["accuracy"]["diff"] == pytest.approx(3 / 6)
    assert paired["escalation_recall"]["diff"] == pytest.approx(2 / 4) and paired["escalation_recall"]["n"] == 4
    assert paired["false_alarm_rate"]["diff"] == pytest.approx(-1 / 2) and paired["false_alarm_rate"]["n"] == 2
    assert paired["macro_f1"]["diff"] > 0 and paired["macro_f1"]["method"] == "paired bootstrap"


def test_rules_are_compared_on_escalation_and_false_alarms_only():
    gold = [E, U, R, N]
    paired = rr.paired(gold, [E, U, R, N], ["URGENT", None, None, "URGENT"], resamples=100, binary_only=True)
    assert set(paired) == {"escalation_recall", "false_alarm_rate"}
    assert paired["escalation_recall"]["diff"] == pytest.approx(0.5)


def test_leakage_flags_copies_and_close_rewordings():
    train = [{"id": "t1", "user_message": "Snake bit my ankle, help!"}, {"id": "t2", "user_message": "how much water"}]
    test = [{"id": "x1", "user_message": "snake bit my ankle help"}, {"id": "x2", "user_message": "sunset time?"},
            {"id": "x3", "user_message": "how much water do I need"}]
    vectors = {"Snake bit my ankle, help!": [1, 0, 0], "how much water": [0, 1, 0], "snake bit my ankle help": [1, 0, 0],
               "sunset time?": [0, 0, 1], "how much water do I need": [0, 0.96, 0.28]}
    flagged = rr.leakage(test, train, embed=lambda texts: np.array([vectors[t] for t in texts], dtype=float))
    assert [(f["id"], f["nearest"], f["same_words"]) for f in flagged] == [("x1", "t1", True), ("x3", "t2", False)]
    assert flagged[1]["cosine"] == pytest.approx(0.96, abs=1e-3)


def test_phone_check_needs_the_same_labels_and_probabilities_within_the_tolerance():
    laptop = [{"id": "a", "label": E, "probs": {k: 0.25 for k in LABELS}}]
    close = [{"id": "a", "label": E, "probs": {k: 0.25 + 5e-5 for k in LABELS}}]
    far = [{"id": "a", "label": E, "probs": {k: 0.25 + 2e-4 for k in LABELS}}]
    other = [{"id": "a", "label": U, "probs": {k: 0.25 for k in LABELS}}]
    assert rr.compare_predictions(laptop, close)["passed"] is True
    assert rr.compare_predictions(laptop, far)["passed"] is False
    result = rr.compare_predictions(laptop, other)
    assert result["passed"] is False and result["label_mismatches"] == ["a"]


def test_phone_check_fails_when_a_message_is_missing():
    laptop = [{"id": "a", "label": E, "probs": {k: 0.25 for k in LABELS}}]
    assert rr.compare_predictions(laptop, [])["passed"] is False


def test_error_sheet_keeps_tags_already_written(tmp_path):
    predictions = [{"id": "a", "gold": U, "label": R, "argmax_label": R, "probs": {E: 0.1, U: 0.2, R: 0.6, N: 0.1},
                    "hazard": "snakebite", "country": None, "user_message": "snake?"},
                   {"id": "b", "gold": N, "label": N, "argmax_label": N, "probs": {E: 0, U: 0, R: 0, N: 1},
                    "hazard": None, "country": "JP", "user_message": "map"}]
    path = tmp_path / "errors.csv"
    rr.write_errors(path, predictions)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [r["id"] for r in rows] == ["a"] and rows[0]["red_flag_prob"] == "0.300" and rows[0]["cause"] == ""
    rows[0]["cause"] = "missing cue"
    rows[0]["note"] = "says snake"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rr.write_errors(path, predictions)
    assert next(csv.DictReader(path.open(encoding="utf-8")))["note"] == "says snake"
    assert rr.failure_causes(path) == {"counts": {"missing cue": 1}, "n_annotated": 1, "n_errors": 1}


def test_an_unknown_cause_is_refused(tmp_path):
    path = tmp_path / "errors.csv"
    path.write_text("id,cause\na,bad luck\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad luck"):
        rr.failure_causes(path)


def test_a_red_flag_phrase_lifts_a_lower_label_to_urgent_and_never_lowers_one():
    texts = ["he had a seizure", "he had a seizure", "how much water"]
    assert rr.with_rules([R, E, N], texts) == [U, E, N]


# ------------------------------------------------------------------- one run against another (row 174)
def test_compare_runs_reads_the_safety_gate_with_the_rules():
    from ota.eval.router_report import compare_runs

    gold = ["EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL"]
    texts = ["he is unconscious", "a small cut", "sore knee", "how much water"]  # only the first has a red flag
    baseline = ["EMERGENCY", "URGENT", "URGENT", "NON_MEDICAL"]
    better = ["ROUTINE", "URGENT", "ROUTINE", "NON_MEDICAL"]  # the rules lift the first back to URGENT
    out = compare_runs(gold, texts, better, baseline, resamples=50)
    assert out["missed_with_rules"] == {"this": 0, "baseline": 0} and out["severe_with_rules"]["this"] == 0
    assert out["safety_gate"]["passed"] and out["with_rules"]["accuracy"]["diff"] == pytest.approx(0.0)

    worse = ["EMERGENCY", "ROUTINE", "ROUTINE", "NON_MEDICAL"]  # misses the URGENT the rules don't see
    out = compare_runs(gold, texts, worse, baseline, resamples=50)
    assert out["missed_with_rules"] == {"this": 1, "baseline": 0} and not out["safety_gate"]["passed"]

    severe = ["NON_MEDICAL", "URGENT", "ROUTINE", "NON_MEDICAL"]
    out = compare_runs(gold, ["he fell", *texts[1:]], severe, baseline, resamples=50)
    assert out["severe_with_rules"]["this"] == 1 and not out["safety_gate"]["passed"]
