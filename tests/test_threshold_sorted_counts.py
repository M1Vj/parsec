"""Sorted threshold counts preserve the exhaustive scan's operating point."""
import math
from unittest.mock import patch

import numpy as np
import pytest

from parsec.metrics import threshold_at_fpr


def scan_reference(labels, scores, target):
    original = np.asarray(scores)
    s = np.asarray(original, dtype=float)
    neg = s[np.asarray(labels) == 0]
    for value in np.unique(s):
        if float(np.mean(neg >= value)) <= target:
            return float(value)
    if original.dtype.kind == "f" and original.dtype.itemsize < s.dtype.itemsize:
        with np.errstate(over="ignore", under="ignore"):
            return float(np.nextafter(original.max(), original.dtype.type(np.inf)))
    return math.nextafter(float(s.max()), math.inf)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int64])
def test_matches_exhaustive_scan_at_attainable_fpr_boundaries(dtype):
    rng = np.random.default_rng(123)
    for n in [1, 2, 7, 31, 100]:
        y = rng.integers(0, 2, n)
        y[0] = 0
        scores = rng.integers(-9, 10, n).astype(dtype)
        denominator = int((y == 0).sum())
        targets = {0.0, 0.01, 0.05, 0.5, 1.0}
        for k in range(denominator + 1):
            fpr = k / denominator
            targets.update([fpr, max(0.0, math.nextafter(fpr, -math.inf)),
                            min(1.0, math.nextafter(fpr, math.inf))])
        for target in targets:
            actual = threshold_at_fpr(y, scores, target)
            assert actual == scan_reference(y, scores, target)
            assert type(actual) is float


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("target", [0.0, 0.25, 0.5, 1.0])
def test_ties_signed_zero_and_extrema(dtype, target):
    info = np.finfo(dtype)
    scores = np.array([-info.max, -0.0, 0.0, info.smallest_subnormal,
                       info.max, info.max], dtype=dtype)
    y = [0, 1, 0, 1, 0, 1]
    assert threshold_at_fpr(y, scores, target) == scan_reference(y, scores, target)


def test_keeps_candidate_scores_from_positive_rows():
    # The most permissive candidate can be a positive-only score, not a negative.
    assert threshold_at_fpr([0, 1, 0], [0.1, 0.2, 0.9], 0.5) == 0.2


def test_large_distinct_input_does_not_rescan_negative_means():
    scores = np.arange(20000, dtype=float)
    labels = np.zeros(scores.size, dtype=int)
    # Regression guard against a separate mean over all negatives per candidate.
    with patch("parsec.metrics.np.mean", side_effect=AssertionError("negative rescan")):
        assert threshold_at_fpr(labels, scores, 0.01) == 19800.0


@pytest.mark.parametrize("labels,scores,target", [
    ([0], [float("nan")], 0.1), ([0], [float("inf")], 0.1),
    ([0], [-float("inf")], 0.1), ([0], [1], -0.1),
    ([0], [1], 1.1), ([0], [1], float("nan")),
    ([1], [1], 0.1), ([], [], 0.1), ([0], [[1]], 0.1),
    ([0, 1], [1], 0.1), ([2], [1], 0.1),
])
def test_invalid_inputs_still_rejected(labels, scores, target):
    with pytest.raises(ValueError):
        threshold_at_fpr(labels, scores, target)


@pytest.mark.parametrize("target_type", [float, np.float16, np.float32, np.float64])
def test_preserves_scalar_target_comparison(target_type):
    for n in [3, 7, 10, 31]:
        scores = np.arange(n, dtype=float)
        labels = np.zeros(n, dtype=int)
        for k in range(n + 1):
            target = target_type(k / n)
            assert threshold_at_fpr(labels, scores, target) == scan_reference(labels, scores, target)
