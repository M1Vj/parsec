"""Unit, property, and Gherkin-mapped tests for Phase 2 additive metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from parsec.metrics import (
    aurc,
    eval_at_fixed_threshold,
    group_fpr_disparity,
    holm_bonferroni,
    selective_risk_coverage,
    spearman_rank_corr,
    threshold_at_fpr,
)


# ---------------------------------------------------------------------------
# Feature: Transferred fixed-threshold evaluation (never re-fit on eval)
# ---------------------------------------------------------------------------

def test_eval_at_fixed_threshold_matches_transferred_calib_tau():
    """Scenario: Transferred calibration threshold evaluates shift without leakage."""
    y_cal = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p_cal = np.array([0.05, 0.10, 0.20, 0.30, 0.60, 0.75, 0.85, 0.95])
    tau = threshold_at_fpr(y_cal, p_cal, target_fpr=0.25)

    y_eval = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p_eval = np.array([0.15, 0.35, 0.45, 0.55, 0.25, 0.50, 0.80, 0.90])
    res = eval_at_fixed_threshold(y_eval, p_eval, tau)

    assert res["tau"] == pytest.approx(tau)
    assert res["coverage"] == pytest.approx(1.0)
    assert res["n_retained"] == 8
    assert res["n_total"] == 8
    assert res["n_pos"] == 4
    assert res["n_neg"] == 4
    pred = (p_eval >= tau).astype(int)
    assert res["risk"] == pytest.approx(np.mean(pred != y_eval))
    assert res["fpr"] == pytest.approx(np.mean(pred[y_eval == 0] == 1))
    assert res["tpr"] == pytest.approx(np.mean(pred[y_eval == 1] == 1))


def test_eval_at_fixed_threshold_pos_inf_and_empty_classes():
    """Scenario: Unbounded tau=+inf predicts zero positives; missing class yields NaN."""
    y = np.array([0, 0, 1, 1])
    p = np.array([0.2, 0.8, 0.4, 0.99])
    res = eval_at_fixed_threshold(y, p, tau=float("inf"))
    assert math.isinf(res["tau"]) and res["tau"] > 0
    assert res["fpr"] == 0.0
    assert res["tpr"] == 0.0
    assert res["risk"] == pytest.approx(0.5)

    # All-negative sample -> tpr is NaN
    res_neg = eval_at_fixed_threshold([0, 0, 0], [0.1, 0.6, 0.9], tau=0.5)
    assert res_neg["n_pos"] == 0
    assert res_neg["n_neg"] == 3
    assert math.isnan(res_neg["tpr"])
    assert res_neg["fpr"] == pytest.approx(2.0 / 3.0)

    # All-positive sample -> fpr is NaN
    res_pos = eval_at_fixed_threshold([1, 1], [0.2, 0.9], tau=0.5)
    assert res_pos["n_neg"] == 0
    assert math.isnan(res_pos["fpr"])
    assert res_pos["tpr"] == pytest.approx(0.5)


def test_eval_at_fixed_threshold_with_coverage_subset():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.05, 0.48, 0.52, 0.90, 0.95])
    res = eval_at_fixed_threshold(y, p, tau=0.5, coverage=0.6)
    assert res["n_retained"] == 3
    assert res["coverage"] == pytest.approx(0.6)
    # Top 3 confident are 0.05 (y=0), 0.95 (y=1), 0.90 (y=1) -> zero errors
    assert res["risk"] == 0.0

    with pytest.raises(ValueError):
        eval_at_fixed_threshold(y, p, tau=float("nan"))
    with pytest.raises(ValueError):
        eval_at_fixed_threshold(y, p, tau=0.5, coverage=0.0)


# ---------------------------------------------------------------------------
# Feature: Exact AURC with tie grouping
# ---------------------------------------------------------------------------

def test_aurc_exact_values_and_tie_invariance():
    """Scenario: Perfect ranking yields lower AURC; tied confidences are order-invariant."""
    y = np.array([0, 0, 1, 1])
    p_perfect = np.array([0.1, 0.2, 0.8, 0.9])
    assert aurc(y, p_perfect, tau=0.5) == pytest.approx(0.0)

    p_all_wrong = np.array([0.9, 0.8, 0.2, 0.1])
    assert aurc(y, p_all_wrong, tau=0.5) == pytest.approx(1.0)

    # 4 unique confidences: errors at lowest confidence -> risks [0, 0, 1/3, 1/2] -> mean = 5/24
    y4 = np.array([1, 0, 1, 0])
    p4 = np.array([0.95, 0.10, 0.40, 0.60])  # errors on indices 2, 3 (conf 0.60, 0.60)
    conf_unique = np.array([0.95, 0.90, 0.60, 0.55])
    assert aurc(y4, p4, conf=conf_unique, tau=0.5) == pytest.approx((0.0 + 0.0 + 1 / 3 + 0.5) / 4.0)

    # Tied confidences must be invariant to permutation of tied rows
    conf_tied = np.array([0.9, 0.9, 0.5, 0.5])
    a1 = aurc(y4, p4, conf=conf_tied, tau=0.5)
    perm = np.array([1, 0, 3, 2])
    a2 = aurc(y4[perm], p4[perm], conf=conf_tied[perm], tau=0.5)
    assert a1 == pytest.approx(a2)

    # All equal confidence -> equals overall error rate
    assert aurc(y4, p4, conf=np.ones(4), tau=0.5) == pytest.approx(0.5)


def test_aurc_good_confidence_beats_inverted_confidence():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=200)
    p = np.clip(np.where(y == 1, rng.normal(0.7, 0.25, 200), rng.normal(0.3, 0.25, 200)), 0.01, 0.99)
    good_conf = np.maximum(p, 1.0 - p)
    bad_conf = -good_conf
    assert aurc(y, p, conf=good_conf) < aurc(y, p, conf=bad_conf)


# ---------------------------------------------------------------------------
# Feature: Subgroup FPR disparity (ESL fairness + abstention)
# ---------------------------------------------------------------------------

def test_group_fpr_disparity_basic_and_abstention_and_ref_group():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9, 0.2, 0.6, 0.7, 0.8, 0.85, 0.9])
    groups = np.array(["native"] * 6 + ["esl_a"] * 6)

    res = group_fpr_disparity(y, p, groups, tau=0.5, ref_group="native")
    assert res["groups"]["native"]["fpr"] == pytest.approx(0.0)
    assert res["groups"]["esl_a"]["fpr"] == pytest.approx(0.75)
    assert res["worst_group"] == "esl_a"
    assert res["best_group"] == "native"
    assert res["max_min_gap"] == pytest.approx(0.75)
    assert res["ref_group"] == "native"
    assert res["ref_gap"] == pytest.approx(0.75)

    # Abstaining on the three ESL false-positive humans eliminates the FPR gap
    abst = np.array([False] * 6 + [False, True, True, True, False, False])
    res_abst = group_fpr_disparity(y, p, groups, tau=0.5, abstain_mask=abst, ref_group="native")
    assert res_abst["groups"]["esl_a"]["fpr"] == pytest.approx(0.0)
    assert res_abst["groups"]["esl_a"]["abstain_rate"] == pytest.approx(0.5)
    assert res_abst["max_min_gap"] == pytest.approx(0.0)
    assert res_abst["ref_gap"] == pytest.approx(0.0)


def test_group_fpr_disparity_invalid_ref_group_raises():
    with pytest.raises(ValueError):
        group_fpr_disparity([0, 1], [0.2, 0.8], ["a", "a"], tau=0.5, ref_group="missing")


# ---------------------------------------------------------------------------
# Feature: Holm-Bonferroni FWER adjustment
# ---------------------------------------------------------------------------

def test_holm_bonferroni_exact_step_down_sequence_and_dict():
    """Scenario: Exact Holm-Bonferroni monotonicity, clipping, and order preservation."""
    # Classic textbook example: [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> cummax=0.06)
    res = holm_bonferroni([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    assert res["adjusted_p"] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert res["reject"] == [True, False, False, True]
    assert res["alpha"] == pytest.approx(0.05)

    # Dict preserves keys
    res_d = holm_bonferroni({"h2": 0.01, "h4": 0.5, "h1": 0.005}, alpha=0.05)
    assert list(res_d["adjusted_p"].keys()) == ["h2", "h4", "h1"]
    assert res_d["adjusted_p"]["h1"] == pytest.approx(0.015)
    assert res_d["adjusted_p"]["h2"] == pytest.approx(0.02)
    assert res_d["adjusted_p"]["h4"] == pytest.approx(0.5)
    assert res_d["reject"] == {"h2": True, "h4": False, "h1": True}

    # Clipping at 1.0 and empty input
    assert holm_bonferroni([0.8, 0.9])["adjusted_p"] == pytest.approx([1.0, 1.0])
    assert holm_bonferroni([])["adjusted_p"] == []
    assert holm_bonferroni({})["adjusted_p"] == {}


def test_holm_bonferroni_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        holm_bonferroni([-0.01, 0.2])
    with pytest.raises(ValueError):
        holm_bonferroni([0.1, 1.05])
    with pytest.raises(ValueError):
        holm_bonferroni([0.1, float("nan")])
    with pytest.raises(ValueError):
        holm_bonferroni([0.1], alpha=1.0)


# ---------------------------------------------------------------------------
# Feature: Pure-NumPy Spearman rank correlation
# ---------------------------------------------------------------------------

def test_spearman_rank_corr_exact_and_ties():
    assert spearman_rank_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)
    assert spearman_rank_corr([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) == pytest.approx(-1.0)

    # Known tie example: x=[1, 2, 2, 3], y=[10, 20, 30, 40]
    # rx = [1, 2.5, 2.5, 4], ry = [1, 2, 3, 4] -> Pearson(rx, ry) = 4.5 / sqrt(4.5 * 5) = sqrt(0.9)
    expected = math.sqrt(0.9)
    assert spearman_rank_corr([1, 2, 2, 3], [10, 20, 30, 40]) == pytest.approx(expected, abs=1e-12)

    # Constant input -> NaN
    assert math.isnan(spearman_rank_corr([1, 1, 1], [1, 2, 3]))
    assert math.isnan(spearman_rank_corr([1.0], [2.0]))


def test_eval_at_fixed_threshold_edge_cases():
    """Negative-inf tau predicts all positive; coverage=1.0 matches None; invalid inputs fail."""
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.20, 0.40, 0.90])

    res_ninf = eval_at_fixed_threshold(y, p, tau=float("-inf"))
    assert math.isinf(res_ninf["tau"]) and res_ninf["tau"] < 0
    assert res_ninf["fpr"] == pytest.approx(1.0)
    assert res_ninf["tpr"] == pytest.approx(1.0)
    assert res_ninf["risk"] == pytest.approx(0.5)

    assert eval_at_fixed_threshold(y, p, tau=0.5, coverage=1.0) == eval_at_fixed_threshold(
        y, p, tau=0.5, coverage=None
    )

    single = eval_at_fixed_threshold([1], [0.8], tau=0.5)
    assert single["n_total"] == 1 and single["tpr"] == 1.0 and math.isnan(single["fpr"])

    with pytest.raises(ValueError):
        eval_at_fixed_threshold([], [], tau=0.5)
    with pytest.raises(ValueError):
        eval_at_fixed_threshold(y, p, tau=0.5, coverage=1.1)


def test_aurc_edge_cases_and_validation():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8])
    # tau=+inf predicts all 0 -> errors are exactly the positive class (50%)
    assert aurc(y, p, conf=np.ones(4), tau=float("inf")) == pytest.approx(0.5)
    # Single sample
    assert aurc([1], [0.9], tau=0.5) == pytest.approx(0.0)
    assert aurc([1], [0.1], tau=0.5) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        aurc(y, p, conf=[0.1, 0.2], tau=0.5)
    with pytest.raises(ValueError):
        aurc(y, p, conf=[0.1, float("nan"), 0.3, 0.4], tau=0.5)
    with pytest.raises(ValueError):
        aurc(y, p, tau=float("nan"))
    with pytest.raises(ValueError):
        aurc([], [], tau=0.5)


def test_group_fpr_disparity_missing_negatives_and_validation():
    # Group 'ai_only' has zero human negatives -> NaN FPR ignored in worst/best selection
    y = np.array([0, 0, 1, 1, 1, 1])
    p = np.array([0.2, 0.8, 0.9, 0.9, 0.7, 0.85])
    groups = np.array(["mixed", "mixed", "mixed", "ai_only", "ai_only", "ai_only"])
    res = group_fpr_disparity(y, p, groups, tau=0.5, ref_group="ai_only")
    assert math.isnan(res["groups"]["ai_only"]["fpr"])
    assert res["worst_group"] == "mixed"
    assert res["best_group"] == "mixed"
    assert res["max_min_gap"] == pytest.approx(0.0)
    assert math.isnan(res["ref_gap"])

    # No negatives in any group -> worst_group/best_group None, gaps NaN
    res_none = group_fpr_disparity([1, 1], [0.8, 0.9], ["a", "b"], tau=0.5)
    assert res_none["worst_group"] is None
    assert res_none["best_group"] is None
    assert math.isnan(res_none["max_min_gap"])

    with pytest.raises(ValueError):
        group_fpr_disparity(y, p, groups, tau=0.5, abstain_mask=[False, True])
    with pytest.raises(ValueError):
        group_fpr_disparity(y, p, groups[:3], tau=0.5)


def test_holm_bonferroni_boundary_and_monotonicity():
    # Boundary p=0.0, exact adj==alpha, p=1.0
    res = holm_bonferroni([0.0, 0.025, 1.0], alpha=0.05)
    assert res["adjusted_p"] == pytest.approx([0.0, 0.05, 1.0])
    assert res["reject"] == [True, True, False]

    # Single hypothesis
    one = holm_bonferroni([0.04], alpha=0.05)
    assert one["adjusted_p"] == pytest.approx([0.04])
    assert one["reject"] == [True]

    # Sorted raw p-values yield non-decreasing adjusted p-values
    raw = [0.001, 0.015, 0.016, 0.02, 0.4]
    adj = holm_bonferroni(raw, alpha=0.05)["adjusted_p"]
    assert all(adj[i] <= adj[i + 1] + 1e-12 for i in range(len(adj) - 1))

    with pytest.raises(ValueError):
        holm_bonferroni([0.1], alpha=0.0)
    with pytest.raises(ValueError):
        holm_bonferroni(np.zeros((2, 2)), alpha=0.05)


def test_spearman_rank_corr_nonlinear_monotone_and_validation():
    x = np.linspace(-3.0, 3.0, 25)
    assert spearman_rank_corr(x, np.exp(x)) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        spearman_rank_corr([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        spearman_rank_corr([1.0, float("inf")], [1.0, 2.0])
