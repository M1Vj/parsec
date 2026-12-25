"""Percentile bootstrap confidence intervals for every reported metric.

Primary method: Efron, "Bootstrap Methods: Another Look at the Jackknife"
(Annals of Statistics, 1979); the percentile interval follows Efron &
Tibshirani, "An Introduction to the Bootstrap" (1993). Rows are resampled
with replacement (all input arrays jointly by row index) ``n_resamples``
times (default 2000, seed 0); the interval is the ``alpha/2`` and
``1 - alpha/2`` percentiles of the replicate statistics. Replicates that
return NaN (e.g. a resample missing one class for a rate metric) are dropped;
if more than 10% are NaN the interval is refused rather than silently
narrowed.
"""

from __future__ import annotations

import numpy as np

from parsec import metrics as _metrics

__all__ = [
    "bootstrap_ci",
    "bootstrap_ci_metric",
    "cluster_bootstrap_ci",
    "paired_bootstrap_diff_ci",
]

_MAX_NAN_FRAC = 0.10
_METRIC_NAMES = ("ece", "brier", "auprc", "auroc", "risk_at_fpr", "tpr_at_fpr")


def bootstrap_ci(stat_fn, data, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI for ``stat_fn(*data)`` resampled jointly by row."""
    arrays = tuple(np.asarray(d) for d in data)
    n = arrays[0].shape[0]
    if n == 0:
        raise ValueError("empty data")
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("all data arrays must share their first dimension")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rng = np.random.default_rng(seed)
    # Consume one jointly sampled row at a time instead of retaining the
    # n_resamples-by-n index matrix. Reuse the same seeded generator.
    reps = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        ix = rng.integers(0, n, size=n)
        reps[i] = stat_fn(*[a[ix] for a in arrays])
    ok = reps[~np.isnan(reps)]
    if ok.size == 0:
        raise ValueError("statistic returned NaN on every replicate")
    if ok.size < (1.0 - _MAX_NAN_FRAC) * n_resamples:
        raise ValueError(f"statistic returned NaN on {n_resamples - ok.size}/{n_resamples} replicates")
    lo, hi = np.percentile(ok, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "lo": float(lo),
        "hi": float(hi),
        "point": float(stat_fn(*arrays)),
        "n_resamples": int(n_resamples),
        "n_usable": int(ok.size),
        "alpha": float(alpha),
        "seed": int(seed),
    }


def bootstrap_ci_metric(
    y_true,
    y_prob,
    metric: str,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    target_fpr: float = 0.01,
    n_bins: int = 15,
) -> dict:
    """Bootstrap CI for a named head metric over paired ``(y_true, y_prob)`` rows.

    ``metric`` is one of ``ece``, ``brier``, ``auprc``, ``auroc``,
    ``risk_at_fpr`` or ``tpr_at_fpr`` (the last two at ``target_fpr``).
    """
    if metric == "ece":
        fn = lambda yt, yp: _metrics.expected_calibration_error(yt, yp, n_bins=n_bins)
    elif metric == "brier":
        fn = _metrics.brier_score
    elif metric == "auprc":
        fn = _metrics.average_precision
    elif metric == "auroc":
        fn = _metrics.auroc
    elif metric == "risk_at_fpr":
        fn = lambda yt, yp: _metrics.selective_risk_coverage(yt, yp, target_fpr=target_fpr)["risk"]
    elif metric == "tpr_at_fpr":
        fn = lambda yt, yp: _metrics.selective_risk_coverage(yt, yp, target_fpr=target_fpr)["tpr"]
    else:
        raise ValueError(f"unknown metric {metric!r}; choose from {_METRIC_NAMES}")
    out = bootstrap_ci(fn, (y_true, y_prob), n_resamples=n_resamples, alpha=alpha, seed=seed)
    out["metric"] = metric
    out["target_fpr"] = float(target_fpr)
    return out


# ---------------------------------------------------------------------------
# Phase 2 additive cluster & paired bootstrap estimators (resolves issue #28)
# ---------------------------------------------------------------------------

def _group_cluster_rows(cluster_ids, n: int) -> list[np.ndarray]:
    cids = np.asarray(cluster_ids)
    if cids.ndim != 1 or cids.shape[0] != n:
        raise ValueError(f"cluster_ids must be 1-D with length {n}, got shape {cids.shape}")
    _, inv = np.unique(cids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    splits = np.cumsum(counts[:-1])
    return list(np.split(order, splits))


def cluster_bootstrap_ci(
    stat_fn,
    data,
    cluster_ids,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Cluster-level percentile bootstrap CI for ``stat_fn(*data)``.

    Resamples unique ``cluster_ids`` with replacement and concatenates all rows
    belonging to each sampled cluster (handling arbitrary cluster sizes
    deterministically). Replicates returning NaN are dropped up to the 10% cap.
    """
    arrays = tuple(np.asarray(d) for d in data)
    if not arrays:
        raise ValueError("empty data")
    n = arrays[0].shape[0]
    if n == 0:
        raise ValueError("empty data")
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("all data arrays must share their first dimension")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    cluster_rows = _group_cluster_rows(cluster_ids, n)
    n_clusters = len(cluster_rows)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        ix = np.concatenate([cluster_rows[c] for c in sampled])
        reps[i] = stat_fn(*[a[ix] for a in arrays])
    ok = reps[~np.isnan(reps)]
    if ok.size == 0:
        raise ValueError("statistic returned NaN on every replicate")
    if ok.size < (1.0 - _MAX_NAN_FRAC) * n_resamples:
        raise ValueError(f"statistic returned NaN on {n_resamples - ok.size}/{n_resamples} replicates")
    lo, hi = np.percentile(ok, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "lo": float(lo),
        "hi": float(hi),
        "point": float(stat_fn(*arrays)),
        "n_resamples": int(n_resamples),
        "n_usable": int(ok.size),
        "n_clusters": int(n_clusters),
        "alpha": float(alpha),
        "seed": int(seed),
    }


def paired_bootstrap_diff_ci(
    stat_fn,
    data_a,
    data_b,
    cluster_ids=None,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Paired bootstrap CI and continuity-corrected p-values for ``stat_a - stat_b``.

    Uses identical resample indices (or identical resampled clusters when
    ``cluster_ids`` is given) on both arms. Continuity-corrected p-values use
    ``(1 + count) / (n_usable + 1)`` so reported p-values are never exact zero.
    """
    arrays_a = tuple(np.asarray(d) for d in data_a)
    arrays_b = tuple(np.asarray(d) for d in data_b)
    if not arrays_a or not arrays_b:
        raise ValueError("empty data")
    n = arrays_a[0].shape[0]
    if n == 0:
        raise ValueError("empty data")
    if any(a.shape[0] != n for a in arrays_a) or any(b.shape[0] != n for b in arrays_b):
        raise ValueError("all data arrays in data_a and data_b must share the same length")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    if cluster_ids is not None:
        cluster_rows = _group_cluster_rows(cluster_ids, n)
        n_clusters = len(cluster_rows)
    else:
        cluster_rows = None
        n_clusters = int(n)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        if cluster_rows is not None:
            sampled = rng.integers(0, n_clusters, size=n_clusters)
            ix = np.concatenate([cluster_rows[c] for c in sampled])
        else:
            ix = rng.integers(0, n, size=n)
        va = float(stat_fn(*[a[ix] for a in arrays_a]))
        vb = float(stat_fn(*[b[ix] for b in arrays_b]))
        diffs[i] = va - vb

    ok = diffs[~np.isnan(diffs)]
    if ok.size == 0:
        raise ValueError("statistic difference returned NaN on every replicate")
    if ok.size < (1.0 - _MAX_NAN_FRAC) * n_resamples:
        raise ValueError(f"statistic difference returned NaN on {n_resamples - ok.size}/{n_resamples} replicates")

    point_a = float(stat_fn(*arrays_a))
    point_b = float(stat_fn(*arrays_b))
    diff_point = float(point_a - point_b)
    lo, hi = np.percentile(ok, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    n_ok = int(ok.size)
    p_greater = float((1 + int(np.sum(ok <= 0.0))) / (n_ok + 1))
    p_less = float((1 + int(np.sum(ok >= 0.0))) / (n_ok + 1))
    p_two_sided = float(min(1.0, 2.0 * min(p_greater, p_less)))
    return {
        "point_a": point_a,
        "point_b": point_b,
        "diff_point": diff_point,
        "lo": float(lo),
        "hi": float(hi),
        "p_two_sided": p_two_sided,
        "p_greater": p_greater,
        "p_less": p_less,
        "n_resamples": int(n_resamples),
        "n_usable": n_ok,
        "n_clusters": int(n_clusters),
        "alpha": float(alpha),
        "seed": int(seed),
    }
