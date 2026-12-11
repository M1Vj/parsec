"""Tests for Phase 2 shift-aware & style-stratified conformal prediction (SS-WCP, H3)."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from parsec import ss_wcp
from parsec.conformal import marginal_coverage, split_conformal_threshold
from parsec.metrics import aurc, group_fpr_disparity
from parsec.shift_conformal import (
    LengthBinnedMCP,
    MahalanobisOODGate,
    SSWCP,
    assign_style_clusters,
    barber_tv_bound,
    effective_sample_size,
    encode_tau_json,
    fit_density_ratio_irls,
    fit_style_clusters,
    predict_density_ratio,
    weighted_conformal_threshold,
)


def test_weighted_conformal_threshold_matches_split_conformal_when_uniform():
    """Scenario: Exact parity with split_conformal_threshold and unbounded +inf boundary."""
    scores = np.array([0.05, 0.12, 0.25, 0.40, 0.55, 0.70, 0.82, 0.91, 0.97])
    for alpha in (0.05, 0.10, 0.20, 0.30):
        t_split = split_conformal_threshold(scores, alpha=alpha)
        t_weighted = weighted_conformal_threshold(scores, np.ones_like(scores), test_weight=1.0, alpha=alpha)
        if math.isinf(t_split):
            assert math.isinf(t_weighted) and t_weighted > 0
        else:
            assert t_weighted == pytest.approx(t_split)

    # Large test_weight pushes point-mass > alpha -> unbounded +inf
    t_inf = weighted_conformal_threshold(scores, np.ones_like(scores), test_weight=5.0, alpha=0.10)
    assert math.isinf(t_inf) and t_inf > 0
    assert encode_tau_json(t_inf) == {"tau": None, "tau_unbounded": True}
    assert encode_tau_json(0.42) == {"tau": 0.42}


def test_effective_sample_size_and_barber_tv_bound():
    w_unif = np.ones(100)
    ess = effective_sample_size(w_unif)
    assert ess["n_eff"] == pytest.approx(100.0)
    assert ess["n_eff_ratio"] == pytest.approx(1.0)
    assert barber_tv_bound(w_unif) == pytest.approx(0.0)

    # Concentrated weights -> low ESS, high TV
    w_skew = np.array([100.0] + [1.0] * 99)
    ess_skew = effective_sample_size(w_skew)
    assert ess_skew["n_eff_ratio"] < 0.05
    assert barber_tv_bound(w_skew) > 0.4


def test_density_ratio_irls_bayes_prior_invariance_and_shift_recovery():
    """Scenario: No shift with imbalanced n_c != n_t yields w ~ 1; shifted target yields higher w."""
    rng = np.random.default_rng(7)
    Xc = rng.normal(0.0, 1.0, size=(600, 4))
    Xt_same = rng.normal(0.0, 1.0, size=(150, 4))  # 4:1 sample imbalance, identical distribution
    m_null = fit_density_ratio_irls(Xc, Xt_same, l2=2.0, n_folds=5, w_max=10.0, seed=0)
    w_null = predict_density_ratio(rng.normal(0.0, 1.0, size=(300, 4)), m_null)
    assert 0.80 <= float(np.median(w_null)) <= 1.25
    assert m_null["oof_n_eff_ratio"] > 0.85

    # Covariate shift: target shifted to +1.5 along dim 0
    Xt_shift = rng.normal([1.5, 0.0, 0.0, 0.0], 1.0, size=(400, 4))
    m_shift = fit_density_ratio_irls(Xc, Xt_shift, l2=1.0, n_folds=5, w_max=10.0, seed=0)
    w_at_target = predict_density_ratio(rng.normal([1.5, 0.0, 0.0, 0.0], 1.0, size=(200, 4)), m_shift)
    w_at_source = predict_density_ratio(rng.normal([0.0, 0.0, 0.0, 0.0], 1.0, size=(200, 4)), m_shift)
    assert float(np.mean(w_at_target)) > 2.5 * float(np.mean(w_at_source))
    assert np.all((w_at_target >= 0.1) & (w_at_target <= 10.0))


def test_style_clusters_silhouette_and_min_stratum_fallback():
    rng = np.random.default_rng(13)
    # 4 well-separated style clusters of 300 points each
    centers = np.array([[-4, -4], [-4, 4], [4, -4], [4, 4]], dtype=float)
    X = np.vstack([rng.normal(c, 0.4, size=(300, 2)) for c in centers])
    model = fit_style_clusters(X, k_candidates=(2, 4, 6), min_stratum_size=250, seed=0)
    assert model["k"] == 4
    assert not model["fallback_to_k1"]
    assert min(model["cluster_sizes"]) >= 250
    labels = assign_style_clusters(X, model)
    assert labels.shape == (1200,)
    assert len(np.unique(labels)) == 4

    # Small fixture where no k in (4, 6, 8) satisfies min_stratum_size=250 -> graceful fallback to k=1
    X_small = rng.normal(0.0, 1.0, size=(50, 2))
    m_fb = fit_style_clusters(X_small, k_candidates=(4, 6, 8), min_stratum_size=250, seed=0)
    assert m_fb["k"] == 1
    assert m_fb["fallback_to_k1"]
    assert np.all(assign_style_clusters(X_small, m_fb) == 0)


def test_length_binned_mcp_and_mahalanobis_ood_gate():
    rng = np.random.default_rng(21)
    n = 1000
    y = rng.integers(0, 2, size=n)
    lengths = rng.integers(50, 450, size=n)
    # Short human texts get higher false AI scores than long human texts
    base_p = np.where(y == 1, 0.85, np.where(lengths < 150, 0.45, 0.10))
    p = np.clip(base_p + rng.normal(0.0, 0.08, size=n), 0.001, 0.999)

    mcp = LengthBinnedMCP(bin_width=100).fit(p[:500], y[:500], lengths[:500], alpha=0.05, human_only=True)
    pred = mcp.predict(p[500:], lengths[500:])
    assert pred["sets"].shape == (500, 2)
    assert np.all(~pred["abstain"])
    # Human FPR on short texts stays controlled near alpha=0.05
    short_human = (y[500:] == 0) & (lengths[500:] < 100)
    assert float(np.mean(pred["pred"][short_human] == 1)) <= 0.12

    # Mahalanobis OOD gate separates ID vs OOD
    X_id = rng.normal(0.0, 1.0, size=(400, 6))
    X_ood = rng.normal(4.0, 1.0, size=(200, 6))
    gate = MahalanobisOODGate(reg=1e-4).fit(X_id[:200])
    tau_ood = gate.calibrate_threshold(X_id[200:], alpha=0.10)
    assert float(np.mean(gate.predict_abstain(X_ood, tau_ood))) > 0.95
    assert float(np.mean(gate.confidence(X_id[:200]))) > float(np.mean(gate.confidence(X_ood)))


def test_sswcp_all_five_nested_ablations_and_json_unbounded_sentinel():
    """Gherkin H3 Scenario: All 5 nested ablations run on one unified SSWCP interface."""
    rng = np.random.default_rng(31)

    def make_split(n: int, shift: float = 0.0):
        # 2 style clusters (native vs ESL-like), shift moves feature 0
        is_esl = rng.uniform(0, 1, n) < 0.5
        X_style = np.where(is_esl[:, None], rng.normal(3.0, 0.5, (n, 2)), rng.normal(-3.0, 0.5, (n, 2)))
        X_shift = rng.normal(shift, 1.0, size=(n, 4))
        y = rng.integers(0, 2, size=n)
        # ESL human texts have higher false AI probability; shifted points have higher noise
        p_raw = np.where(
            y == 1,
            0.88 - 0.15 * shift + rng.normal(0.0, 0.08, n),
            np.where(is_esl, 0.35 + rng.normal(0.0, 0.10, n), 0.08 + rng.normal(0.0, 0.05, n)),
        )
        p = np.clip(p_raw, 0.001, 0.999)
        lengths = rng.integers(50, 350, size=n)
        return p, y, X_style, X_shift, lengths, is_esl

    p_fit, y_fit, xs_fit, xsh_fit, l_fit, _ = make_split(800, shift=0.0)
    p_conf, y_conf, xs_conf, xsh_conf, l_conf, _ = make_split(1200, shift=0.0)
    p_ev, y_ev, xs_ev, xsh_ev, l_ev, is_esl_ev = make_split(1200, shift=0.8)

    configs = [
        ("global_split_conformal", dict(use_style_mondrian=False, use_length_mcp=False, use_density_weights=False)),
        ("length_binned_mcp", dict(use_style_mondrian=False, use_length_mcp=True, use_density_weights=False)),
        ("ss_mcp", dict(use_style_mondrian=True, use_length_mcp=False, use_density_weights=False)),
        ("ps_wcp", dict(use_style_mondrian=False, use_length_mcp=False, use_density_weights=True)),
        ("ss_wcp", dict(use_style_mondrian=True, use_length_mcp=False, use_density_weights=True)),
    ]

    for expected_name, kwargs in configs:
        model = SSWCP(k_candidates=(2,), min_stratum_size=100, seed=0, **kwargs)
        assert model.variant_name == expected_name
        model.fit_structure(
            X_style_fit=xs_fit,
            X_shift_fit=xsh_fit,
            X_shift_unlabeled=xsh_ev,
            token_lengths_fit=l_fit,
        )
        model.calibrate(
            p_conf, y_conf,
            X_style_conf=xs_conf, X_shift_conf=xsh_conf, token_lengths_conf=l_conf,
            alpha=0.10,
        )
        out = model.predict(p_ev, X_style_eval=xs_ev, X_shift_eval=xsh_ev, token_lengths_eval=l_ev)
        assert out["sets"].shape == (1200, 2)
        assert out["abstain"].shape == (1200,)
        assert out["pred"].shape == (1200,)
        assert set(np.unique(out["pred"]).tolist()).issubset({-1, 0, 1})
        assert np.all(out["pred"][out["abstain"]] == -1)
        assert 0.0 < out["n_eff_ratio"] <= 1.0
        assert 0.0 <= out["tv_bound"] <= 1.0

        # JSON summary is strict RFC 8259 JSON
        js = model.to_json_summary()
        assert js["variant"] == expected_name
        json.dumps(js, allow_nan=False)

    # Verify H3a SS-MCP class-conditional human alpha=0.05 controls ESL human FPR dramatically better than global
    glob_cc = SSWCP(use_style_mondrian=False, use_length_mcp=False, use_density_weights=False)
    glob_cc.fit_structure().calibrate(p_conf, y_conf, alpha=0.10, class_conditional_human_alpha=0.05)
    out_glob = glob_cc.predict(p_ev)

    ss_cc = SSWCP(use_style_mondrian=True, use_length_mcp=False, use_density_weights=False, k_candidates=(2,), min_stratum_size=100)
    ss_cc.fit_structure(X_style_fit=xs_fit).calibrate(
        p_conf, y_conf, X_style_conf=xs_conf, alpha=0.10, class_conditional_human_alpha=0.05
    )
    out_ss = ss_cc.predict(p_ev, X_style_eval=xs_ev)

    esl_human = (y_ev == 0) & is_esl_ev
    fpr_glob_esl = float(np.mean(out_glob["pred"][esl_human] == 1))
    fpr_ss_esl = float(np.mean(out_ss["pred"][esl_human] == 1))
    assert fpr_ss_esl < 0.08
    assert fpr_ss_esl <= fpr_glob_esl

    # Verify unbounded sentinel on tiny calib_conf (n=2, alpha=0.10)
    tiny = SSWCP(use_style_mondrian=False, use_length_mcp=False, use_density_weights=False)
    tiny.fit_structure().calibrate([0.1, 0.9], [0, 1], alpha=0.10)
    tiny_json = tiny.to_json_summary()
    assert tiny_json["global_threshold"] == {"tau": None, "tau_unbounded": True}
    assert ss_wcp.SSWCP is SSWCP


def test_ps_wcp_recovers_coverage_under_covariate_shift_h3b():
    """Gherkin H3b Scenario: Weighted conformal recovers coverage when high-error region is upweighted."""
    rng = np.random.default_rng(77)

    # Feature x in {low-risk region ~ N(0,1), high-risk region ~ N(3,1)}
    def gen_pop(n: int, p_high: float):
        is_high = rng.uniform(0, 1, n) < p_high
        x = np.where(is_high[:, None], rng.normal(3.0, 0.8, (n, 3)), rng.normal(0.0, 0.8, (n, 3)))
        y = rng.integers(0, 2, size=n)
        # Model is confident & accurate in low-risk region, noisier in high-risk region
        noise = np.where(is_high, 0.32, 0.05)
        p = np.clip(np.where(y == 1, 0.88, 0.12) + rng.normal(0.0, noise), 0.001, 0.999)
        return p, y, x

    # Source has 15% high-risk; target has 85% high-risk (pure covariate shift)
    p_fit, y_fit, x_fit = gen_pop(1200, p_high=0.15)
    p_conf, y_conf, x_conf = gen_pop(1500, p_high=0.15)
    p_ev, y_ev, x_ev = gen_pop(1500, p_high=0.85)

    unweighted = SSWCP(use_style_mondrian=False, use_length_mcp=False, use_density_weights=False)
    unweighted.fit_structure().calibrate(p_conf, y_conf, alpha=0.10)
    cov_unw = marginal_coverage(unweighted.predict(p_ev)["sets"], y_ev)

    weighted = SSWCP(use_style_mondrian=False, use_length_mcp=False, use_density_weights=True, w_max=10.0, seed=0)
    weighted.fit_structure(X_shift_fit=x_fit, X_shift_unlabeled=x_ev).calibrate(
        p_conf, y_conf, X_shift_conf=x_conf, alpha=0.10
    )
    out_w = weighted.predict(p_ev, X_shift_eval=x_ev)
    cov_w = marginal_coverage(out_w["sets"], y_ev)

    # Unweighted under-covers under covariate shift; PS-WCP recovers ~0.90 coverage
    assert cov_unw < 0.85
    assert 0.86 <= cov_w <= 0.95
    assert out_w["n_eff_ratio"] >= 0.15


def test_p0_1_mondrian_min_human_stratum_guard_spec_and_starvation_prevention():
    """P0-1 Guard: min_human_stratum_size >= 250 prevents tau=+inf starvation at alpha=0.01."""
    repo_root = Path(__file__).resolve().parents[2]
    spec = yaml.safe_load((repo_root / "configs" / "phase2" / "phase2_spec.yaml").read_text(encoding="utf-8"))

    # 1. Pre-registered spec locks P0-1 constants
    ss_cfg = spec["statistics"]["ss_wcp"]
    assert ss_cfg["k_candidates"] == [4, 6]
    assert ss_cfg["min_stratum_size"] >= 250
    assert ss_cfg["min_human_stratum_size"] >= 250
    assert 1.0 / (ss_cfg["min_human_stratum_size"] + 1) <= 0.004 < spec["statistics"]["conformal_alpha_esl_fpr"]
    fracs = spec["splits"]["bucket_fractions"]
    assert sum(fracs.values()) == pytest.approx(1.0)

    # 2. fit_style_clusters defaults honor P0-1 (k_candidates=(4, 6), min_stratum_size=250)
    sig = inspect.signature(fit_style_clusters)
    assert tuple(sig.parameters["k_candidates"].default) == (4, 6)
    assert sig.parameters["min_stratum_size"].default == 250
    assert "min_human_stratum_size" in sig.parameters
    assert "y_calib_fit" in sig.parameters

    # 3. Starved human stratum (n_h = 80 < 99) at alpha=0.01 produces tau=+inf (unbounded)
    rng = np.random.default_rng(2026)
    centers = np.array([[-6, -6], [-6, 6], [6, -6], [6, 6]], dtype=float)
    X_starved = np.vstack([rng.normal(c, 0.3, size=(160, 2)) for c in centers])
    y_starved = np.tile(np.array([0, 1]), 320)  # 80 humans + 80 AI per stratum
    p_starved = np.clip(np.where(y_starved == 1, 0.9, 0.1) + rng.normal(0.0, 0.05, 640), 0.001, 0.999)

    # Without P0-1 floor (forcing k=4 with min_stratum_size=100), alpha=0.01 starves every stratum to +inf
    cp_starved = SSWCP(
        use_style_mondrian=True,
        use_length_mcp=False,
        use_density_weights=False,
        k_candidates=(4,),
        min_stratum_size=100,
        seed=0,
    )
    cp_starved.fit_structure(X_style_fit=X_starved).calibrate(
        p_starved, y_starved, X_style_conf=X_starved, alpha=0.10, class_conditional_human_alpha=0.01
    )
    pred_starved = cp_starved.predict(p_starved[:40], X_style_eval=X_starved[:40])
    assert pred_starved["unbounded_frac"] == pytest.approx(1.0)
    starved_js = cp_starved.to_json_summary()
    assert all(
        st["human"]["tau_unbounded"] is True and st["human"]["tau"] is None
        for st in starved_js["strata_thresholds"].values()
    )

    # With P0-1 floor min_stratum_size=250 on the 640-row fixture (160/cluster < 250) -> graceful fallback to k=1
    m_fb = fit_style_clusters(X_starved, k_candidates=(4, 6), min_stratum_size=250, seed=0)
    assert m_fb["k"] == 1
    assert m_fb["fallback_to_k1"] is True

    # 4. P0-1 compliant fixture (>= 250 humans per stratum across K=4) yields finite tau at alpha=0.01
    X_ok = np.vstack([rng.normal(c, 0.3, size=(520, 2)) for c in centers])
    y_ok = np.tile(np.array([0, 1]), 1040)  # 260 humans + 260 AI per stratum (520 total)
    p_ok = np.clip(np.where(y_ok == 1, 0.9, 0.1) + rng.normal(0.0, 0.05, 2080), 0.001, 0.999)

    cp_ok = SSWCP(
        use_style_mondrian=True,
        use_length_mcp=False,
        use_density_weights=False,
        k_candidates=(4, 6),
        min_stratum_size=250,
        seed=0,
    )
    cp_ok.fit_structure(X_style_fit=X_ok).calibrate(
        p_ok, y_ok, X_style_conf=X_ok, alpha=0.10, class_conditional_human_alpha=0.01
    )
    assert cp_ok.style_model_ is not None
    assert cp_ok.style_model_["k"] == 4
    assert cp_ok.style_model_["fallback_to_k1"] is False
    ok_js = cp_ok.to_json_summary()
    for st in ok_js["strata_thresholds"].values():
        assert st["human"]["n_conf"] >= 250
        assert st["human"]["tau"] is not None
        assert "tau_unbounded" not in st["human"]
    pred_ok = cp_ok.predict(p_ok[:40], X_style_eval=X_ok[:40])
    assert pred_ok["unbounded_frac"] == pytest.approx(0.0)


def test_sswcp_lifecycle_errors_and_threshold_edge_cases():
    with pytest.raises(ValueError, match="mutually exclusive"):
        SSWCP(use_style_mondrian=True, use_length_mcp=True)

    m = SSWCP(use_style_mondrian=True, use_density_weights=False)
    with pytest.raises(RuntimeError, match="fit_structure"):
        m.calibrate([0.2, 0.8], [0, 1], X_style_conf=np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="calibrate"):
        m.predict([0.2, 0.8], X_style_eval=np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="calibrate"):
        m.to_json_summary()

    # Weighted threshold edge cases
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert weighted_conformal_threshold(scores, np.ones(5), test_weight=0.0, alpha=0.20) == pytest.approx(0.4)
    assert math.isinf(weighted_conformal_threshold(scores, np.zeros(5), test_weight=1.0, alpha=0.10))
    with pytest.raises(ValueError):
        weighted_conformal_threshold(scores, np.array([-1.0, 1, 1, 1, 1]), alpha=0.1)
    with pytest.raises(ValueError):
        encode_tau_json(float("nan"))
    with pytest.raises(ValueError):
        encode_tau_json(float("-inf"))


def test_length_binned_mcp_two_sided_and_mahalanobis_class_conditional_singular():
    rng = np.random.default_rng(88)
    y = rng.integers(0, 2, size=300)
    p = np.clip(np.where(y == 1, 0.85, 0.15) + rng.normal(0.0, 0.15, 300), 0.01, 0.99)
    lens = rng.integers(0, 200, size=300)  # bins 0, 1 only

    # Two-sided abstaining mode + unseen bin fallback (nearest & global)
    for fb in ("nearest", "global"):
        mcp = LengthBinnedMCP(bin_width=100, fallback=fb).fit(p, y, lens, alpha=0.10, human_only=False)
        out = mcp.predict(p[:20], np.full(20, 950))  # unseen bin 9
        assert out["unseen_bin_frac"] == pytest.approx(1.0)
        assert out["sets"].shape == (20, 2)
        assert set(np.unique(out["pred"]).tolist()).issubset({-1, 0, 1})

    # Class-conditional Mahalanobis with rank-deficient collinear features (regularized safely)
    base = rng.normal(0.0, 1.0, size=(200, 2))
    X_sing = np.column_stack([base, base[:, 0] * 2.0])  # exact collinearity
    y_m = (base[:, 0] > 0).astype(int)
    gate = MahalanobisOODGate(reg=1e-4)
    with pytest.raises(RuntimeError):
        gate.score_ood(X_sing)
    gate.fit(X_sing, y_calib_fit=y_m)
    assert gate.means_ is not None and gate.means_.shape == (2, 3)
    with pytest.raises(RuntimeError):
        gate.predict_abstain(X_sing)
    tau = gate.calibrate_threshold(X_sing, alpha=0.10)
    assert np.isfinite(tau)
    assert gate.predict_abstain(X_sing).shape == (200,)
