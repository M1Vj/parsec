"""Tests for Phase 2 pure-NumPy calibrators and D-QATS (H2)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from parsec import dqats
from parsec.calibration import calibrated_proba, fit_temperature
from parsec.calibrators import (
    apply_dirichlet,
    apply_dqats,
    apply_dqats_with_diagnostics,
    apply_isotonic,
    apply_platt,
    apply_spline,
    apply_static_qats,
    fit_dirichlet,
    fit_dqats,
    fit_isotonic,
    fit_platt,
    fit_spline,
    fit_static_qats,
    predict_dose,
)
from parsec.metrics import brier_score, expected_calibration_error, spearman_rank_corr


def _make_miscalibrated_data(n: int = 1200, seed: int = 42):
    rng = np.random.default_rng(seed)
    true_z = rng.normal(0.0, 1.5, size=n)
    true_p = 1.0 / (1.0 + np.exp(-true_z))
    y = (rng.uniform(0.0, 1.0, size=n) < true_p).astype(int)
    # Overconfident + biased logits
    raw_z = 2.8 * true_z + 0.7
    logits_2d = np.column_stack([-0.5 * raw_z, 0.5 * raw_z])
    return raw_z, logits_2d, y


def test_platt_dirichlet_isotonic_spline_improve_calibration_out_of_sample():
    z_fit, z2_fit, y_fit = _make_miscalibrated_data(1200, seed=1)
    z_ev, z2_ev, y_ev = _make_miscalibrated_data(1200, seed=2)

    p_raw = 1.0 / (1.0 + np.exp(-z_ev))
    ece_raw = expected_calibration_error(y_ev, p_raw)
    brier_raw = brier_score(y_ev, p_raw)

    # Platt
    platt = fit_platt(z_fit, y_fit)
    p_platt = apply_platt(z_ev, platt)
    assert platt["converged"]
    assert expected_calibration_error(y_ev, p_platt) < 0.3 * ece_raw
    assert brier_score(y_ev, p_platt) < brier_raw

    # Dirichlet
    diri = fit_dirichlet(z2_fit, y_fit)
    p_diri = apply_dirichlet(z2_ev, diri)
    assert diri["converged"]
    assert expected_calibration_error(y_ev, p_diri) < 0.35 * ece_raw
    assert brier_score(y_ev, p_diri) < brier_raw

    # Isotonic (PAVA)
    iso = fit_isotonic(z_fit, y_fit)
    p_iso = apply_isotonic(z_ev, iso)
    assert expected_calibration_error(y_ev, p_iso) < 0.4 * ece_raw
    assert brier_score(y_ev, p_iso) < brier_raw
    # Strict monotonicity on sorted inputs
    grid = np.linspace(-8.0, 8.0, 200)
    assert np.all(np.diff(apply_isotonic(grid, iso)) >= -1e-12)

    # Monotone spline
    spl = fit_spline(z_fit, y_fit, n_knots=6, l2=1e-2)
    p_spl = apply_spline(z_ev, spl)
    assert expected_calibration_error(y_ev, p_spl) < 0.35 * ece_raw
    assert brier_score(y_ev, p_spl) < brier_raw
    assert np.all(np.diff(apply_spline(grid, spl)) >= -1e-12)


def test_isotonic_pava_exact_tie_invariance():
    scores = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    y = np.array([1, 0, 1, 0, 1])
    p1 = fit_isotonic(scores, y)
    # Swap tied middle elements
    perm = np.array([0, 2, 1, 3, 4])
    p2 = fit_isotonic(scores[perm], y[perm])
    assert p1["x_knots"] == pytest.approx(p2["x_knots"])
    assert p1["y_knots"] == pytest.approx(p2["y_knots"])


def test_static_qats_handles_heterogeneous_logit_magnitude_overconfidence():
    """Scenario: High-|z| logits are much more overconfident than low-|z| logits."""
    rng = np.random.default_rng(10)
    n = 3000
    z_raw = rng.normal(0.0, 2.5, size=n)
    # True temperature grows strongly with |z|
    true_t = 0.7 + 1.8 * (np.abs(z_raw) / 2.5) ** 2
    y = (rng.uniform(0.0, 1.0, size=n) < (1.0 / (1.0 + np.exp(-z_raw / true_t)))).astype(int)

    z_fit, y_fit = z_raw[:1500], y[:1500]
    z_ev, y_ev = z_raw[1500:], y[1500:]

    g_fit = fit_temperature(z_fit, y_fit)
    p_global = calibrated_proba(z_ev, g_fit["temperature"])

    q_fit = fit_static_qats(z_fit, y_fit, n_quantiles=5)
    p_qats = apply_static_qats(z_ev, q_fit)

    assert q_fit["nll_after"] <= q_fit["nll_global_temp"] + 1e-6
    assert brier_score(y_ev, p_qats) < brier_score(y_ev, p_global)
    assert expected_calibration_error(y_ev, p_qats) < expected_calibration_error(y_ev, p_global)


def test_dqats_beats_global_temp_and_static_qats_under_dose_shift_h2():
    """Gherkin H2 Scenario: Under k=0..4 paraphrase dose shift, D-QATS beats global T & static QATS."""
    rng = np.random.default_rng(2026)

    def gen_dose_split(n: int):
        dose_k = rng.integers(0, 5, size=n).astype(float)
        # Structural/rhythm features correlated with dose k (never lexical n-grams)
        feats = np.column_stack([
            0.8 * dose_k + rng.normal(0.0, 0.5, size=n),
            -0.5 * dose_k + rng.normal(0.0, 0.6, size=n),
            0.3 * dose_k**1.2 + rng.normal(0.0, 0.4, size=n),
        ])
        z_raw = rng.normal(0.0, 3.0, size=n)
        # Overconfidence escalates sharply with dose k (half-life decay toward prior 0.5)
        true_t = 1.0 + 1.5 * dose_k + 0.6 * (dose_k ** 2)
        true_p = 1.0 / (1.0 + np.exp(-z_raw / true_t))
        y = (rng.uniform(0.0, 1.0, size=n) < true_p).astype(int)
        return z_raw, y, feats, dose_k

    z_fit, y_fit, x_fit, k_fit = gen_dose_split(3000)
    z_ev, y_ev, x_ev, k_ev = gen_dose_split(3000)

    g_fit = fit_temperature(z_fit, y_fit)
    p_global = calibrated_proba(z_ev, g_fit["temperature"])

    sq_fit = fit_static_qats(z_fit, y_fit, n_quantiles=5)
    p_sq = apply_static_qats(z_ev, sq_fit)

    dq_fit = fit_dqats(z_fit, y_fit, x_fit, dose_targets=k_fit, n_quantiles=5)
    diag = apply_dqats_with_diagnostics(z_ev, x_ev, dq_fit)
    p_dq = diag["probs"]

    # Dose-transfer Spearman rho must cleanly exceed H2 kill gate (>= 0.30)
    rho = spearman_rank_corr(diag["d_hat"], k_ev)
    assert rho > 0.80
    assert np.allclose(apply_dqats(z_ev, x_ev, dq_fit), p_dq)
    assert np.allclose(predict_dose(x_ev, dq_fit), diag["d_hat"])

    # Temperature must escalate with dose k so probabilities decay toward 0.5 at high dose
    mean_t_k0 = float(np.mean(diag["temperatures"][k_ev == 0]))
    mean_t_k4 = float(np.mean(diag["temperatures"][k_ev == 4]))
    assert mean_t_k4 > 2.0 * mean_t_k0

    # D-QATS beats global T-scaling and static QATS out-of-sample
    ece_global = expected_calibration_error(y_ev, p_global)
    ece_sq = expected_calibration_error(y_ev, p_sq)
    ece_dq = expected_calibration_error(y_ev, p_dq)
    assert ece_dq < 0.7 * ece_global
    assert ece_dq < 0.85 * ece_sq
    assert brier_score(y_ev, p_dq) < brier_score(y_ev, p_sq)


def test_dqats_unsupervised_fallback_and_facade_exports():
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 2.0, size=400)
    y = (rng.uniform(0, 1, 400) < (1.0 / (1.0 + np.exp(-z / 2.0)))).astype(int)
    feats = rng.normal(0.0, 1.0, size=(400, 3))
    params = dqats.fit_dqats(z, y, feats, dose_targets=None)
    assert params["dose_mode"] == "unsupervised"
    probs = dqats.apply_dqats(z, feats, params)
    assert probs.shape == (400,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert dqats.fit_dqats is fit_dqats
    assert dqats.apply_dqats is apply_dqats


def test_calibrators_2d_logits_extreme_values_and_json_serializable():
    """All 6 calibrators accept 2-D/1-D logits, survive extreme magnitudes, and serialize to strict JSON."""
    z_fit, z2_fit, y_fit = _make_miscalibrated_data(400, seed=101)
    rng = np.random.default_rng(102)
    feats_fit = rng.normal(0.0, 1.0, size=(400, 2))
    dose_fit = rng.integers(0, 4, size=400).astype(float)

    extreme_1d = np.array([-500.0, -50.0, 0.0, 50.0, 500.0])
    extreme_2d = np.column_stack([-0.5 * extreme_1d, 0.5 * extreme_1d])
    extreme_feats = np.array([[-1e4, 1e4], [0.0, 0.0], [1e4, -1e4], [5.0, 5.0], [-5.0, -5.0]])

    platt = fit_platt(z2_fit, y_fit)
    diri = fit_dirichlet(z_fit, y_fit)
    iso = fit_isotonic(z2_fit, y_fit)
    spl = fit_spline(z2_fit, y_fit, n_knots=5)
    sq = fit_static_qats(z2_fit, y_fit, n_quantiles=5)
    dq = fit_dqats(z2_fit, y_fit, feats_fit, dose_targets=dose_fit, n_quantiles=5)

    for params in (platt, diri, iso, spl, sq, dq):
        json.dumps(params, allow_nan=False)

    for probs in (
        apply_platt(extreme_2d, platt),
        apply_dirichlet(extreme_1d, diri),
        apply_isotonic(extreme_2d, iso),
        apply_spline(extreme_2d, spl),
        apply_static_qats(extreme_2d, sq),
    ):
        assert probs.shape == (5,)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    diag = apply_dqats_with_diagnostics(extreme_2d, extreme_feats, dq)
    assert np.all(np.isfinite(diag["probs"]))
    assert np.all((diag["probs"] >= 0.0) & (diag["probs"] <= 1.0))
    assert np.all((diag["temperatures"] >= dq["t_min"] - 1e-12) & (diag["temperatures"] <= dq["t_max"] + 1e-12))


def test_calibrators_degenerate_constant_inputs_and_validation():
    """Constant logits, zero-variance features, constant dose targets, and invalid args."""
    y = np.array([0, 1] * 40)
    z_const = np.zeros(80, dtype=float)
    feats_const = np.ones((80, 3), dtype=float)
    dose_const = np.full(80, 2.0, dtype=float)

    spl = fit_spline(z_const, y, n_knots=4)
    assert np.all(np.isfinite(apply_spline(z_const, spl)))

    sq = fit_static_qats(z_const, y, n_quantiles=5)
    assert len(sq["centers"]) == 1
    assert np.all(np.isfinite(apply_static_qats(z_const, sq)))

    dq = fit_dqats(z_const, y, feats_const, dose_targets=dose_const, n_quantiles=5)
    probs = apply_dqats(z_const, feats_const, dq)
    assert np.all(np.isfinite(probs))

    with pytest.raises(ValueError):
        predict_dose(np.ones((10, 2)), dq)
    with pytest.raises(ValueError):
        fit_platt([0.1, float("nan")], [0, 1])
    with pytest.raises(ValueError):
        fit_static_qats([0.1, 0.2], [0, 1], t_min=5.0, t_max=1.0)
    with pytest.raises(ValueError):
        fit_dqats([0.1, 0.2], [0, 1], np.ones((2, 2)), l2_dose=-1.0)
