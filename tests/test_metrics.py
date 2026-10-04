import numpy as np

from parsec.metrics import (
    average_precision,
    auroc,
    brier_decomposition,
    brier_score,
    calibration_table,
    coverage_accuracy_curve,
    expected_calibration_error,
    selective_risk_coverage,
    threshold_at_fpr,
)


def _calibrated(rng, n=20000):
    p = rng.uniform(0.05, 0.95, size=n)
    return (rng.uniform(size=n) < p).astype(int), p


def test_perfectly_calibrated_bernoulli_scores_near_zero_ece():
    rng = np.random.default_rng(0)
    y, p = _calibrated(rng)
    ece = expected_calibration_error(y, p)
    assert ece < 0.015, ece


def test_debiased_ece_below_classical_on_calibrated():
    rng = np.random.default_rng(1)
    y, p = _calibrated(rng)
    assert expected_calibration_error(y, p, debias=True) <= expected_calibration_error(
        y, p, debias=False
    )


def test_constant_confident_predictor_scores_near_max_ece():
    rng = np.random.default_rng(2)
    y = (rng.uniform(size=4000) < 0.5).astype(int)
    ece = expected_calibration_error(y, np.ones(4000))
    # Accuracy ~0.5 at confidence 1.0, so ECE ~ 0.5: maximally miscalibrated.
    assert 0.4 < ece <= 0.6, ece


def test_brier_decomposition_identity():
    rng = np.random.default_rng(3)
    y = (rng.uniform(size=5000) < 0.4).astype(int)
    p = np.clip(rng.normal(0.4, 0.25, size=5000), 0.01, 0.99)
    d = brier_decomposition(y, p)
    assert abs(d["check"]) < 1e-9, d  # exact Murphy partition of binned preds
    assert d["within_bin"] >= 0
    assert d["brier_binned"] >= 0
    assert d["reliability"] >= 0 and d["resolution"] >= 0
    assert 0 <= d["uncertainty"] <= 0.25


def test_threshold_at_fpr_caps_empirical_fpr():
    rng = np.random.default_rng(4)
    neg = rng.normal(0.0, 1.0, size=3000)
    pos = rng.normal(3.0, 1.0, size=3000)
    s = np.concatenate([neg, pos])
    y = np.concatenate([np.zeros(3000, int), np.ones(3000, int)])
    tau = threshold_at_fpr(y, s, 0.01)
    assert np.mean(neg >= tau) <= 0.01 + 1e-12
    assert np.mean(pos >= tau) > 0.5


def test_selective_risk_coverage_reports_matched_fpr_point():
    rng = np.random.default_rng(5)
    y = (rng.uniform(size=6000) < 0.5).astype(int)
    p = np.clip(np.where(y == 1, rng.normal(0.7, 0.15, 6000), rng.normal(0.3, 0.15, 6000)), 0.01, 0.99)
    r = selective_risk_coverage(y, p, target_fpr=0.01)
    assert r["coverage"] == 1.0 and r["n_retained"] == 6000
    assert r["fpr"] <= 0.01 + 1e-12
    r_half = selective_risk_coverage(y, p, target_fpr=0.01, coverage=0.5)
    assert abs(r_half["coverage"] - 0.5) < 1e-9
    assert r_half["risk"] <= r["risk"] + 1e-12  # confident half errs less


def test_coverage_accuracy_curve_monotone_coverages():
    rng = np.random.default_rng(6)
    y = (rng.uniform(size=2000) < 0.5).astype(int)
    p = rng.uniform(size=2000)
    curve = coverage_accuracy_curve(y, p, target_fpr=0.05, coverages=[1.0, 0.5])
    assert [c["coverage"] for c in curve] == [1.0, 0.5]
    assert all(0.0 <= c["risk"] <= 1.0 for c in curve)


def test_auprc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    rng = np.random.default_rng(7)
    yr = (rng.uniform(size=4000) < 0.25).astype(int)
    assert abs(average_precision(yr, rng.uniform(size=4000)) - 0.25) < 0.03


def test_auroc_perfect_and_random():
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    rng = np.random.default_rng(8)
    yr = (rng.uniform(size=4000) < 0.5).astype(int)
    assert abs(auroc(yr, rng.uniform(size=4000)) - 0.5) < 0.03


def test_calibration_table_weights_sum_to_n():
    rng = np.random.default_rng(9)
    y, p = _calibrated(rng, n=1000)
    tab = calibration_table(y, p, n_bins=15)
    assert tab["counts"].sum() == 1000
