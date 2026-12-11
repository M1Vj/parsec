"""Tests for Phase 2 cluster & paired bootstrap estimators (resolving issue #28)."""

from __future__ import annotations

import numpy as np
import pytest

from parsec.bootstrap import (
    bootstrap_ci,
    bootstrap_ci_metric,
    cluster_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from parsec.metrics import brier_score


def test_cluster_bootstrap_matches_row_bootstrap_when_singleton_clusters():
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=60)
    cids = np.arange(60)
    r_row = bootstrap_ci(lambda v: float(np.mean(v)), (x,), n_resamples=400, alpha=0.05, seed=7)
    r_clu = cluster_bootstrap_ci(lambda v: float(np.mean(v)), (x,), cids, n_resamples=400, alpha=0.05, seed=7)
    assert r_clu["point"] == pytest.approx(r_row["point"])
    assert r_clu["lo"] == pytest.approx(r_row["lo"])
    assert r_clu["hi"] == pytest.approx(r_row["hi"])
    assert r_clu["n_clusters"] == 60


def test_cluster_bootstrap_variable_cluster_sizes_and_determinism():
    """Scenario: Unequal cluster sizes yield wider CIs than naive row resampling when clustered."""
    rng = np.random.default_rng(42)
    # 30 source_id clusters of varying sizes (2..8), strong intra-cluster correlation
    cids = []
    vals = []
    for c in range(30):
        sz = 2 + (c % 7)
        cluster_mean = rng.normal(0.0, 2.0)
        cids.extend([f"src_{c:02d}"] * sz)
        vals.extend((cluster_mean + rng.normal(0.0, 0.05, size=sz)).tolist())
    vals_arr = np.asarray(vals)
    cids_arr = np.asarray(cids)

    r1 = cluster_bootstrap_ci(lambda v: float(np.mean(v)), (vals_arr,), cids_arr, n_resamples=500, seed=0)
    r2 = cluster_bootstrap_ci(lambda v: float(np.mean(v)), (vals_arr,), cids_arr, n_resamples=500, seed=0)
    assert r1 == r2
    assert r1["n_clusters"] == 30
    assert r1["lo"] < r1["point"] < r1["hi"]

    # Naive row bootstrap severely underestimates width under strong intra-cluster correlation
    r_naive = bootstrap_ci(lambda v: float(np.mean(v)), (vals_arr,), n_resamples=500, seed=0)
    assert (r1["hi"] - r1["lo"]) > 1.3 * (r_naive["hi"] - r_naive["lo"])


def test_paired_bootstrap_diff_ci_detects_improvement_and_is_antisymmetric():
    """Scenario: Paired bootstrap shares resample indices and never returns exact p=0."""
    rng = np.random.default_rng(99)
    n = 200
    y = rng.integers(0, 2, size=n)
    # Arm A has substantially better Brier than Arm B on the same docs
    p_a = np.clip(np.where(y == 1, 0.85, 0.15) + rng.normal(0.0, 0.08, n), 0.01, 0.99)
    p_b = np.clip(np.where(y == 1, 0.65, 0.35) + rng.normal(0.0, 0.12, n), 0.01, 0.99)
    cids = np.repeat(np.arange(50), 4)

    res_ab = paired_bootstrap_diff_ci(
        brier_score, (y, p_a), (y, p_b), cluster_ids=cids, n_resamples=400, seed=0
    )
    res_ba = paired_bootstrap_diff_ci(
        brier_score, (y, p_b), (y, p_a), cluster_ids=cids, n_resamples=400, seed=0
    )

    # A has lower Brier than B -> diff_point < 0, p_less small, never exact zero
    assert res_ab["diff_point"] == pytest.approx(res_ab["point_a"] - res_ab["point_b"])
    assert res_ab["diff_point"] < 0.0
    assert res_ab["hi"] < 0.0
    assert 0.0 < res_ab["p_less"] <= 1.0 / (res_ab["n_usable"] + 1) + 1e-12
    assert 0.0 < res_ab["p_two_sided"] <= 2.0 / (res_ab["n_usable"] + 1) + 1e-12
    assert res_ab["n_clusters"] == 50

    # Exact antisymmetry on arm swap
    assert res_ab["diff_point"] == pytest.approx(-res_ba["diff_point"])
    assert res_ab["lo"] == pytest.approx(-res_ba["hi"])
    assert res_ab["hi"] == pytest.approx(-res_ba["lo"])
    assert res_ab["p_less"] == pytest.approx(res_ba["p_greater"])
    assert res_ab["p_greater"] == pytest.approx(res_ba["p_less"])
    assert res_ab["p_two_sided"] == pytest.approx(res_ba["p_two_sided"])


def test_paired_bootstrap_identical_arms_has_zero_diff_and_large_p():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, size=80)
    p = rng.uniform(0.1, 0.9, size=80)
    res = paired_bootstrap_diff_ci(brier_score, (y, p), (y, p), n_resamples=200, seed=0)
    assert res["diff_point"] == 0.0
    assert res["lo"] == 0.0 and res["hi"] == 0.0
    assert res["p_two_sided"] == pytest.approx(1.0)


def test_cluster_and_paired_nan_cap_enforced():
    x = np.arange(20, dtype=float)
    cids = np.repeat(np.arange(10), 2)
    with pytest.raises(ValueError, match="NaN"):
        cluster_bootstrap_ci(lambda v: float("nan"), (x,), cids, n_resamples=100)
    with pytest.raises(ValueError, match="NaN"):
        paired_bootstrap_diff_ci(lambda v: float("nan"), (x,), (x,), n_resamples=100)


def test_phase1_bootstrap_ci_metric_still_works():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, size=100)
    p = np.clip(np.where(y == 1, 0.8, 0.2) + rng.normal(0.0, 0.1, 100), 0.01, 0.99)
    out = bootstrap_ci_metric(y, p, "brier", n_resamples=200, seed=0)
    assert out["metric"] == "brier"
    assert out["lo"] <= out["point"] <= out["hi"]


def test_cluster_bootstrap_single_cluster_partial_nan_and_validation():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    # Single cluster: every resample draws that exact cluster -> zero CI width
    r_one = cluster_bootstrap_ci(lambda v: float(np.mean(v)), (x,), ["only"] * 4, n_resamples=120, seed=0)
    assert r_one["n_clusters"] == 1
    assert r_one["lo"] == pytest.approx(2.5)
    assert r_one["hi"] == pytest.approx(2.5)
    assert r_one["point"] == pytest.approx(2.5)

    # Partial NaNs strictly below 10% cap succeed and report n_usable < n_resamples
    calls = {"k": 0}

    def flaky_mean(v):
        calls["k"] += 1
        return float("nan") if calls["k"] <= 5 else float(np.mean(v))

    cids = np.arange(20)
    vals = np.linspace(0.0, 1.0, 20)
    r_partial = cluster_bootstrap_ci(flaky_mean, (vals,), cids, n_resamples=100, seed=0)
    assert r_partial["n_usable"] == 95
    assert r_partial["n_resamples"] == 100

    # Validation checks
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda v: float(np.mean(v)), (), [], n_resamples=100)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda v: float(np.mean(v)), (np.array([]),), [], n_resamples=100)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda v: float(np.mean(v)), (x,), [0, 1], n_resamples=100)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda v: float(np.mean(v)), (x,), np.zeros((4, 1)), n_resamples=100)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda v: float(np.mean(v)), (x,), np.arange(4), n_resamples=50)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda v: float(np.mean(v)), (x,), np.arange(4), n_resamples=100, alpha=1.0)


def test_paired_bootstrap_validation_and_pvalue_bounds():
    rng = np.random.default_rng(17)
    a = rng.normal(0.5, 0.2, size=40)
    b = rng.normal(0.4, 0.2, size=40)

    r1 = paired_bootstrap_diff_ci(lambda v: float(np.mean(v)), (a,), (b,), n_resamples=150, seed=3)
    r2 = paired_bootstrap_diff_ci(lambda v: float(np.mean(v)), (a,), (b,), n_resamples=150, seed=3)
    assert r1 == r2
    assert r1["n_clusters"] == 40
    min_p = 1.0 / (r1["n_usable"] + 1)
    assert min_p <= r1["p_less"] <= 1.0
    assert min_p <= r1["p_greater"] <= 1.0
    assert r1["p_two_sided"] == pytest.approx(min(1.0, 2.0 * min(r1["p_less"], r1["p_greater"])))

    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci(lambda v: float(np.mean(v)), (a,), (b[:10],), n_resamples=100)
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci(lambda v: float(np.mean(v)), (), (b,), n_resamples=100)
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci(lambda v: float(np.mean(v)), (a,), (b,), n_resamples=50)
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci(lambda v: float(np.mean(v)), (a,), (b,), n_resamples=100, alpha=0.0)
