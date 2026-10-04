import numpy as np
import pytest

from parsec.conformal import (
    abstain_from_sets,
    marginal_coverage,
    mean_set_size,
    nonconformity_scores,
    prediction_sets,
    split_conformal_threshold,
)


def test_threshold_uses_finite_sample_correction():
    s = np.arange(1, 101, dtype=float)  # n = 100
    tau = split_conformal_threshold(s, alpha=0.1)
    # ceil(101 * 0.9) = 91 -> 91st smallest = 91.0 (naive 90% quantile gives 90.x).
    assert tau == 91.0


def test_coverage_lands_within_nominal_band_on_random_data():
    rng = np.random.default_rng(0)
    n_cal, n_test, c = 2000, 2000, 2
    cal_p = rng.uniform(size=(n_cal, c))
    cal_p /= cal_p.sum(axis=1, keepdims=True)
    cal_y = rng.integers(0, c, size=n_cal)
    tau = split_conformal_threshold(nonconformity_scores(cal_p, cal_y), alpha=0.1)
    test_p = rng.uniform(size=(n_test, c))
    test_p /= test_p.sum(axis=1, keepdims=True)
    test_y = rng.integers(0, c, size=n_test)
    cov = marginal_coverage(prediction_sets(test_p, tau), test_y)
    assert 0.87 <= cov <= 0.95, cov


def test_sharp_probs_give_singletons_no_abstention():
    p = np.array([[0.99, 0.01], [0.02, 0.98], [0.97, 0.03]])
    sets = prediction_sets(p, tau=0.05)  # include labels with prob >= 0.95
    assert sets.tolist() == [[True, False], [False, True], [True, False]]
    assert not abstain_from_sets(sets).any()
    assert marginal_coverage(sets, np.array([0, 1, 0])) == 1.0


def test_ambiguous_probs_abstain():
    p = np.array([[0.55, 0.45], [0.5, 0.5]])
    sets = prediction_sets(p, tau=0.4)  # include labels with prob >= 0.6
    assert sets.tolist() == [[False, False], [False, False]]
    assert abstain_from_sets(sets).all()
    assert mean_set_size(sets) == 0.0
    sets2 = prediction_sets(p, tau=0.6)  # include labels with prob >= 0.4
    assert sets2.tolist() == [[True, True], [True, True]]
    assert abstain_from_sets(sets2).all()
    assert mean_set_size(sets2) == 2.0


def test_nonconformity_scores_validation():
    with pytest.raises(ValueError):
        nonconformity_scores(np.array([[0.5, 0.5]]), np.array([2]))
    with pytest.raises(ValueError):
        split_conformal_threshold(np.array([]), alpha=0.1)
    with pytest.raises(ValueError):
        split_conformal_threshold(np.array([0.5]), alpha=1.5)
