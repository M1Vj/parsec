"""Deterministic regressions for corrected ranks and their consumers."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from parsec.conformal import (
    abstain_from_sets,
    marginal_coverage,
    mean_set_size,
    prediction_sets,
    split_conformal_threshold,
)


@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_undersized_calibration_returns_positive_infinity(n):
    tau = split_conformal_threshold(np.linspace(-2.0, 3.0, n), alpha=0.1)
    assert type(tau) is float
    assert tau == float("inf")


def test_exchangeable_three_score_counterexample_has_full_coverage():
    covered = []
    for scores in permutations([0.25, 0.5, 0.75]):
        tau = split_conformal_threshold(scores[:2], alpha=0.1)
        sets = prediction_sets([[scores[2], 1.0 - scores[2]]], tau)
        covered.append(bool(sets[0, 1]))
    assert sum(covered) == 6  # Previously 4/6, below the requested 90%.


def test_unbounded_boundary_matches_exact_rational_oracle():
    # No tolerance: a float just below 1/(n+1) must remain unbounded.
    # Fraction is independent of the production integer comparison.
    for n in range(1, 33):
        scores = np.arange(n, dtype=float)[::-1]
        boundary = 1 / (n + 1)
        for alpha in (np.nextafter(boundary, 0.0), boundary,
                      np.nextafter(boundary, 1.0)):
            exact = (n + 1) * (1 - Fraction.from_float(float(alpha)))
            expected = float("inf") if exact > n else float(n - 1)
            assert split_conformal_threshold(scores, alpha) == expected, (n, alpha)


def test_finite_rank_rounding_policy_is_preserved():
    # This fix is not a migration of ordinary finite ranks to rational math.
    # In particular, n=9 and nominal alpha=0.3 must still select rank seven.
    assert split_conformal_threshold(np.arange(1, 10), 0.3) == 7.0
    for n in range(1, 33):
        scores = np.arange(n, dtype=float)[::-1]
        for j in range(2, n + 1):
            boundary = j / (n + 1)
            for alpha in (np.nextafter(boundary, 0.0), boundary,
                          np.nextafter(boundary, 1.0)):
                k = min(max(int(np.ceil((n + 1) * (1.0 - alpha))), 1), n)
                assert split_conformal_threshold(scores, alpha) == float(k - 1)


@pytest.mark.parametrize("alpha", [np.nextafter(0.0, 1.0), 1e-300])
def test_positive_alpha_near_zero_is_unbounded(alpha):
    assert split_conformal_threshold([0.2, 0.7], alpha) == float("inf")


def test_alpha_near_one_uses_minimum_score():
    assert split_conformal_threshold([0.7, 0.2], np.nextafter(1.0, 0.0)) == 0.2


@pytest.mark.parametrize("scores,alpha,expected", [
    ([0.8, 0.2, 0.4], 0.25, 0.8),  # exactly representable boundary
    ([0.8, 0.2, 0.4], 0.5, 0.4),
    ([0.8, 0.2, 0.4], 0.75, 0.2),
    ([0.2, 0.2, 0.2, 0.2], 0.3, 0.2),
    (list(range(1, 101)), 0.1, 91.0),
    ([-5.0, -1.0, 3.0, 7.0], 0.3, 7.0),
])
def test_ordinary_finite_thresholds_are_preserved(scores, alpha, expected):
    original = np.asarray(scores, dtype=float)
    copy = original.copy()
    assert split_conformal_threshold(original, alpha) == expected
    np.testing.assert_array_equal(original, copy)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1, np.nan, -np.inf, np.inf])
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError, match="alpha"):
        split_conformal_threshold([0.1, 0.2], alpha)


@pytest.mark.parametrize("scores", [[], [[0.2]], [np.nan], [np.inf], [-np.inf]])
def test_invalid_calibration_scores_rejected(scores):
    with pytest.raises(ValueError, match="cal_scores"):
        split_conformal_threshold(scores, 0.1)


@pytest.mark.parametrize("tau", [np.nan, -np.inf])
def test_invalid_nonfinite_threshold_rejected(tau):
    with pytest.raises(ValueError, match="tau"):
        prediction_sets([[0.25, 0.75]], tau)


@pytest.mark.parametrize("classes", [2, 3, 5])
def test_unbounded_threshold_includes_all_labels_and_abstains(classes):
    probs = np.vstack([np.eye(classes), np.full((1, classes), 1.0 / classes)])
    sets = prediction_sets(probs, float("inf"))
    np.testing.assert_array_equal(sets, np.ones(probs.shape, dtype=bool))
    assert abstain_from_sets(sets).all()
    assert mean_set_size(sets) == classes
    assert marginal_coverage(sets, np.arange(len(probs)) % classes) == 1.0


def test_unbounded_single_label_set_does_not_abstain():
    sets = prediction_sets([[1.0]], float("inf"))
    assert sets.tolist() == [[True]]
    assert not abstain_from_sets(sets).any()


@pytest.mark.parametrize("tau", [-1.0, 0.0, 0.25, 0.5, 1.0, 2.0])
def test_finite_prediction_set_comparison_is_unchanged(tau):
    probs = np.array([[0.0, 1.0], [0.25, 0.75], [0.5, 0.5]])
    np.testing.assert_array_equal(prediction_sets(probs, tau), probs >= (1.0 - tau))


def test_unbounded_threshold_does_not_bypass_shape_validation():
    with pytest.raises(ValueError, match="2-D"):
        prediction_sets([0.25, 0.75], float("inf"))
