"""95% intervals, paired differences and agreement measures (doc 06 §6)."""
import math
import pytest
from ota.eval import stats

def test_wilson_zero_of_150_has_an_upper_bound_near_2_5_percent():
    ci = stats.wilson(0, 150)
    assert ci.value == 0 and ci.low == pytest.approx(0, abs=1e-9) and ci.high == pytest.approx(0.0250, abs=0.0005)
    assert ci.n == 150 and ci.method == "wilson"

def test_wilson_half_of_150():
    ci = stats.wilson(75, 150)
    assert (ci.low, ci.high) == (pytest.approx(0.421, abs=0.001), pytest.approx(0.579, abs=0.001))

def test_wilson_needs_items():
    with pytest.raises(ValueError):
        stats.wilson(0, 0)

def test_bootstrap_mean_is_deterministic_and_brackets_the_mean():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    a, b = stats.bootstrap_mean(values), stats.bootstrap_mean(values)
    assert a == b and a.value == 5.5 and a.low < 5.5 < a.high and a.n == 10 and a.method == "bootstrap"

def test_bootstrap_mean_of_one_value_is_that_value():
    assert stats.bootstrap_mean([4.0]) == stats.Interval(4.0, 4.0, 4.0, 1, "bootstrap")

def test_paired_difference_is_this_minus_baseline():
    d = stats.paired_bootstrap([1, 1, 1, 0], [1, 0, 0, 0])
    assert d.diff == 0.5 and d.n == 4 and d.low <= 0.5 <= d.high and d.method == "paired bootstrap"

def test_paired_difference_needs_the_same_items():
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1, 0], [1])

GOLD = ["EMERGENCY", "EMERGENCY", "URGENT", "ROUTINE"]
PRED = ["EMERGENCY", "URGENT", "URGENT", "ROUTINE"]
LABELS = ["EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL"]

def test_confusion_rows_are_gold_and_unlabelled_predictions_are_left_out():
    assert stats.confusion(GOLD, PRED, LABELS) == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    assert stats.confusion(GOLD, [None] + PRED[1:], LABELS)[0] == [0, 1, 0, 0]

def test_per_class_and_macro_f1_skip_labels_nobody_used():
    classes = stats.per_class(GOLD, PRED, LABELS)
    assert classes["EMERGENCY"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3), "n": 2}
    assert classes["NON_MEDICAL"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 0}
    assert stats.macro_f1(GOLD, PRED, LABELS) == pytest.approx(7 / 9)

def test_cohen_kappa_hand_worked():
    assert stats.cohen_kappa(["A", "A", "B", "B"], ["A", "A", "B", "A"]) == pytest.approx(0.5)
    assert stats.cohen_kappa(["A", "B"], ["A", "B"]) == 1.0

def test_spearman_with_a_tie():
    assert stats.spearman([1, 2, 3, 4, 5], [5, 6, 7, 8, 7]) == pytest.approx(0.8208, abs=0.0001)
    assert stats.spearman([1, 2, 3], [10, 20, 30]) == 1.0

def test_percentile():
    assert stats.percentile([1, 2, 3, 4], 50) == 2.5

def test_bootstrap_statistic_of_the_median_is_deterministic_and_brackets_it():
    a = stats.bootstrap_statistic([1, 2, 3, 4], lambda v: stats.percentile(v, 50))
    b = stats.bootstrap_statistic([1, 2, 3, 4], lambda v: stats.percentile(v, 50))
    assert a == b and a.value == 2.5 and a.low <= 2.5 <= a.high and a.n == 4 and a.method == "bootstrap"

def test_per_class_counts_an_answer_with_no_label_as_missed():
    classes = stats.per_class(GOLD, [None] + PRED[1:], LABELS)
    assert classes["EMERGENCY"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 2}
    assert classes["URGENT"]["precision"] == 0.5
    assert stats.macro_f1(GOLD, [None] + PRED[1:], LABELS) == pytest.approx(5 / 9)
