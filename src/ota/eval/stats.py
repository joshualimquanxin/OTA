"""Statistics for the eval harness (doc 06 §6).

Every score the harness reports goes through this module:

- ``wilson``: a 95% interval for a rate such as a pass rate (§6, Wilson score).
- ``bootstrap_mean``, ``bootstrap_statistic``, ``bootstrap_indexes`` and ``paired_bootstrap``: 95% intervals for a mean and for
  the difference between two systems answering the same items (§6, paired
  bootstrap, 1000 resamples, seed 42, so a rerun gives the same numbers).
- ``confusion``, ``per_class`` and ``macro_f1``: the triage confusion matrix and
  the per-label scores (§6, macro F1 over the labels that were used).
- ``cohen_kappa`` and ``spearman``: agreement between two raters, such as the
  judge and the human check (§6, κ and rank correlation for the judge).
- ``percentile``: the linear percentile used for latency and token counts.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats as _scipy_stats

Z95 = 1.959964


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float
    n: int
    method: str


@dataclass(frozen=True)
class Difference:
    diff: float
    low: float
    high: float
    n: int
    method: str = "paired bootstrap"


def wilson(k: int, n: int) -> Interval:
    """Wilson score 95% interval for ``k`` successes out of ``n`` items."""
    if n == 0:
        raise ValueError("no items")
    p = k / n
    z2 = Z95 * Z95
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    return Interval(p, low, high, n, "wilson")


def bootstrap_indexes(
    n: int, statistic: Callable[[np.ndarray], float], *, resamples: int = 1000, seed: int = 42
) -> Interval:
    """Percentile bootstrap 95% interval for any statistic of ``n`` items.

    ``statistic`` gets an array of item positions (all of them for the value, a
    resample drawn with replacement for each interval end) and returns a number.
    Use it when the statistic needs several lists, such as gold and predicted labels.
    """
    value = float(statistic(np.arange(n)))
    if n == 1:
        return Interval(value, value, value, 1, "bootstrap")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    resampled = [float(statistic(row)) for row in idx]
    low, high = np.percentile(resampled, [2.5, 97.5])
    return Interval(value, float(low), float(high), n, "bootstrap")


def bootstrap_statistic(
    values: Sequence[float], statistic: Callable[[Sequence[float]], float], *, resamples: int = 1000, seed: int = 42
) -> Interval:
    """Percentile bootstrap 95% interval for ``statistic`` (such as a percentile) of ``values``."""
    data = np.asarray(values, dtype=float)
    return bootstrap_indexes(len(data), lambda idx: statistic(data[idx]), resamples=resamples, seed=seed)


def bootstrap_mean(values: Sequence[float], *, resamples: int = 1000, seed: int = 42) -> Interval:
    """Percentile bootstrap 95% interval for the mean of ``values``."""
    return bootstrap_statistic(values, np.mean, resamples=resamples, seed=seed)


def paired_bootstrap(
    this: Sequence[float], baseline: Sequence[float], *, resamples: int = 1000, seed: int = 42
) -> Difference:
    """95% interval for mean(this) - mean(baseline), resampling the same items for both."""
    a = np.asarray(this, dtype=float)
    b = np.asarray(baseline, dtype=float)
    if len(a) != len(b):
        raise ValueError("the two systems must answer the same items")
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return Difference(float(a.mean() - b.mean()), float(low), float(high), n)


def confusion(gold: Sequence[str], predicted: Sequence[str | None], labels: Sequence[str]) -> list[list[int]]:
    """Rows are gold labels, columns predicted labels, both in ``labels`` order.

    A prediction outside ``labels`` (including ``None``) is not counted in any column.
    """
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, predicted):
        if g in index and p in index:
            matrix[index[g]][index[p]] += 1
    return matrix


def per_class(gold: Sequence[str], predicted: Sequence[str | None], labels: Sequence[str]) -> dict[str, dict]:
    """Precision, recall, F1 and gold count for each label. Zero denominators give 0.0.

    An item whose prediction is None or outside ``labels`` counts in its gold label's ``n`` and
    recall denominator (it was missed) but in no precision numerator.
    """
    matrix = confusion(gold, predicted, labels)
    out: dict[str, dict] = {}
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        gold_count = sum(1 for g in gold if g == label)  # includes answers with no usable label
        predicted_count = sum(row[i] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / gold_count if gold_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {"precision": precision, "recall": recall, "f1": f1, "n": gold_count}
    return out


def macro_f1(gold: Sequence[str], predicted: Sequence[str | None], labels: Sequence[str]) -> float:
    """Mean F1 over the labels that appear in the gold or the predicted labels."""
    used = set(gold) | {p for p in predicted if p is not None}
    scores = per_class(gold, predicted, labels)
    f1s = [scores[label]["f1"] for label in labels if label in used]
    return sum(f1s) / len(f1s) if f1s else 0.0


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa: agreement beyond chance between two raters on the same items."""
    if len(a) != len(b):
        raise ValueError("the two raters must label the same items")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (ties averaged)."""
    return float(_scipy_stats.spearmanr(x, y).statistic)


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q``-th percentile of ``values`` with linear interpolation."""
    return float(np.percentile(values, q))
