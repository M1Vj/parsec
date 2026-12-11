"""Pure-NumPy shift-aware and style-stratified conformal abstention (PARSEC Phase 2 H3).

Enforces strict separation between structure fitting (``calib_fit`` + optional
unlabeled target batch) and frozen conformal quantile calibration (``calib_conf``)
with zero double-dipping.

Components
----------
* Weighted conformal quantile with exact Tibshirani et al. (1904.06019)
  point-mass ``test_weight`` at ``+inf`` (:func:`weighted_conformal_threshold`),
  Kish ESS (:func:`effective_sample_size`), and Barber et al. (2202.13415)
  empirical total-variation diagnostic (:func:`barber_tv_bound`).
* 5-fold cross-fitted convex L2-regularized logistic density-ratio estimator
  via damped Newton-IRLS (:func:`fit_density_ratio_irls`,
  :func:`predict_density_ratio`).
* Deterministic standardized K-means++ style clustering with silhouette and
  minimum-stratum-size selection (:func:`fit_style_clusters`,
  :func:`assign_style_clusters`).
* Zhu et al. (2505.05084) 1D token-length binned Mondrian baseline
  (:class:`LengthBinnedMCP`).
* Regularized Mahalanobis OOD abstention gate (:class:`MahalanobisOODGate`).
* Unified composed interface (:class:`SSWCP`) covering all 5 nested causal
  ablations via flags.
"""

from __future__ import annotations

import numpy as np

from parsec.calibrators import _newton_irls_logistic
from parsec.conformal import split_conformal_threshold

__all__ = [
    "effective_sample_size",
    "barber_tv_bound",
    "weighted_conformal_threshold",
    "encode_tau_json",
    "fit_density_ratio_irls",
    "predict_density_ratio",
    "fit_style_clusters",
    "assign_style_clusters",
    "LengthBinnedMCP",
    "MahalanobisOODGate",
    "SSWCP",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_probs_2d(probs) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if p.ndim == 1:
        if p.size == 0 or not np.all(np.isfinite(p)):
            raise ValueError("probs must be non-empty and finite")
        if p.min() < -1e-9 or p.max() > 1.0 + 1e-9:
            raise ValueError("1-D probs must lie in [0, 1]")
        p1 = np.clip(p, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])
    if p.ndim == 2 and p.shape[1] == 2:
        if p.shape[0] == 0 or not np.all(np.isfinite(p)):
            raise ValueError("probs must be non-empty and finite")
        if p.min() < -1e-9 or not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("2-D probs rows must be non-negative and sum to 1")
        p = np.clip(p, 0.0, 1.0)
        return p / p.sum(axis=1, keepdims=True)
    raise ValueError(f"probs must be (n,) or (n, 2), got shape {p.shape}")


def _as_binary_labels(y_true, n: int) -> np.ndarray:
    y = np.asarray(y_true)
    if y.ndim != 1 or y.shape[0] != n:
        raise ValueError(f"y_true must be 1-D with length {n}, got shape {y.shape}")
    uniq = np.unique(y)
    if not set(uniq.tolist()).issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"y_true must be binary 0/1, got values {uniq[:8]}")
    return y.astype(int)


def _as_2d_array(X, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty 1-D or 2-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def encode_tau_json(tau: float) -> dict:
    """JSON-safe encoding honoring ``docs/conformal-boundaries.md`` unbounded sentinel."""
    t = float(tau)
    if np.isnan(t) or np.isneginf(t):
        raise ValueError("tau must be finite or +inf")
    if np.isposinf(t):
        return {"tau": None, "tau_unbounded": True}
    return {"tau": t}


# ---------------------------------------------------------------------------
# Diagnostics & weighted conformal quantile (Tibshirani 1904.06019; Barber 2202.13415)
# ---------------------------------------------------------------------------

def effective_sample_size(weights) -> dict:
    """Kish effective sample size ``n_eff = (sum w)^2 / sum(w^2)`` and ratio ``n_eff / n``."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and non-negative")
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s1 <= 0.0 or s2 <= 0.0:
        raise ValueError("weights must have strictly positive sum")
    n_eff = (s1 * s1) / s2
    return {
        "n_eff": float(n_eff),
        "n_eff_ratio": float(n_eff / float(w.size)),
        "n": int(w.size),
    }


def barber_tv_bound(weights) -> float:
    """Empirical total-variation shift diagnostic ``0.5 * mean(|w_norm * n - 1|)``."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and non-negative")
    s1 = float(np.sum(w))
    if s1 <= 0.0:
        raise ValueError("weights must have strictly positive sum")
    w_norm = w / s1
    return float(0.5 * np.mean(np.abs(w_norm * float(w.size) - 1.0)))


def weighted_conformal_threshold(
    cal_scores,
    weights,
    test_weight: float = 1.0,
    alpha: float = 0.10,
) -> float:
    """Tibshirani et al. (1904.06019) weighted conformal quantile with mass at ``+inf``.

    Returns ``float("inf")`` whenever the normalized test point-mass
    ``test_weight / (sum(weights) + test_weight)`` exceeds ``alpha`` (matching
    :func:`parsec.conformal.split_conformal_threshold` exactly when weights are
    uniform and equal to ``test_weight``).
    """
    s = np.asarray(cal_scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    if s.ndim != 1 or s.size == 0 or not np.all(np.isfinite(s)):
        raise ValueError("cal_scores must be a non-empty finite 1-D array")
    if w.shape != s.shape or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite non-negative 1-D array matching cal_scores")
    tw = float(test_weight)
    if not np.isfinite(tw) or tw < 0.0:
        raise ValueError("test_weight must be finite and >= 0")
    alpha_f = float(alpha)
    if not (np.isfinite(alpha_f) and 0.0 < alpha_f < 1.0):
        raise ValueError("alpha must be finite in (0, 1)")

    n = s.size
    w_sum = float(np.sum(w))
    total = w_sum + tw
    if total <= 0.0:
        raise ValueError("sum(weights) + test_weight must be strictly positive")

    # Exact parity with split_conformal_threshold in the uniform-weight case.
    if tw > 0.0 and np.all(w == tw):
        return split_conformal_threshold(s, alpha=alpha_f)

    if w_sum <= 0.0:
        return float("inf")
    if tw > alpha_f * total:
        return float("inf")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    cum_w = np.cumsum(w[order])
    target = (1.0 - alpha_f) * total
    idx = int(np.searchsorted(cum_w, target, side="left"))
    if idx >= n:
        return float("inf")
    return float(s_sorted[idx])


def _weighted_thresholds_batch(
    cal_scores_sorted: np.ndarray,
    cal_cum_w: np.ndarray,
    w_sum: float,
    test_weights: np.ndarray,
    alpha: float,
    uniform_val: float | None = None,
) -> np.ndarray:
    """Vectorized weighted conformal quantile for an array of test weights."""
    tw = np.asarray(test_weights, dtype=float)
    out = np.empty(tw.shape[0], dtype=float)
    n = cal_scores_sorted.size
    if n == 0 or w_sum <= 0.0:
        out.fill(float("inf"))
        return out
    if uniform_val is not None and np.all(tw == uniform_val):
        tau = split_conformal_threshold(cal_scores_sorted, alpha=alpha)
        out.fill(tau)
        return out
    totals = w_sum + tw
    unbounded = tw > (alpha * totals)
    targets = (1.0 - alpha) * totals
    idx = np.searchsorted(cal_cum_w, targets, side="left")
    unbounded = unbounded | (idx >= n)
    safe_idx = np.minimum(idx, n - 1)
    out = np.where(unbounded, float("inf"), cal_scores_sorted[safe_idx])
    return out


# ---------------------------------------------------------------------------
# 5-fold cross-fitted convex Newton-IRLS density-ratio estimator
# ---------------------------------------------------------------------------

def fit_density_ratio_irls(
    X_calib_fit,
    X_target_unlabeled,
    l2: float = 1.0,
    n_folds: int = 5,
    w_max: float = 10.0,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> dict:
    """5-fold cross-fitted convex L2 logistic density-ratio estimator via Newton-IRLS.

    Estimates ``w(x) = P_target(x) / P_calib(x)`` using Bayes' rule:
    ``w(x) = (n_calib / n_target) * (p_hat(x) / (1 - p_hat(x)))`` clipped to
    ``[1 / w_max, w_max]``, where ``p_hat(x) = P(target | x)``.
    """
    Xc = _as_2d_array(X_calib_fit, name="X_calib_fit")
    Xt = _as_2d_array(X_target_unlabeled, name="X_target_unlabeled")
    if Xc.shape[1] != Xt.shape[1]:
        raise ValueError(f"feature dim mismatch: calib {Xc.shape[1]} vs target {Xt.shape[1]}")
    nc, nt = Xc.shape[0], Xt.shape[0]
    if nc < 2 or nt < 2:
        raise ValueError("need at least 2 calibration and 2 target samples")
    l2_f = float(l2)
    w_max_f = float(w_max)
    if not (np.isfinite(l2_f) and l2_f > 0.0):
        raise ValueError(f"l2 must be positive finite, got {l2!r}")
    if not (np.isfinite(w_max_f) and w_max_f >= 1.0):
        raise ValueError(f"w_max must be finite >= 1.0, got {w_max!r}")
    if int(n_folds) < 1:
        raise ValueError("n_folds must be >= 1")

    k_folds = min(int(n_folds), nc, nt)
    rng = np.random.default_rng(seed)
    perm_c = rng.permutation(nc)
    perm_t = rng.permutation(nt)
    folds_c = np.array_split(perm_c, k_folds)
    folds_t = np.array_split(perm_t, k_folds)

    d = Xc.shape[1]

    fold_models: list[dict] = []
    oof_logits = np.empty(nc, dtype=float)
    w_min_f = 1.0 / w_max_f

    for f in range(k_folds):
        if k_folds == 1:
            tr_c_idx = perm_c
            tr_t_idx = perm_t
            val_c_idx = perm_c
        else:
            tr_c_idx = np.concatenate([folds_c[j] for j in range(k_folds) if j != f])
            tr_t_idx = np.concatenate([folds_t[j] for j in range(k_folds) if j != f])
            val_c_idx = folds_c[f]

        X_tr = np.vstack([Xc[tr_c_idx], Xt[tr_t_idx]])
        y_tr = np.concatenate([
            np.zeros(tr_c_idx.size, dtype=int),
            np.ones(tr_t_idx.size, dtype=int),
        ])
        n_tr = float(X_tr.shape[0])
        # Standard L2-regularized logistic objective: sum_i NLL_i + 0.5 * l2 * ||w||^2
        # expressed on mean NLL as l2 / n_tr.
        l2_diag = np.array([l2_f / n_tr] * d + [1e-10], dtype=float)
        mean = np.mean(X_tr, axis=0)
        std = np.std(X_tr, axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        X_tr_std = (X_tr - mean) / std
        X_aug = np.column_stack([X_tr_std, np.ones(X_tr_std.shape[0], dtype=float)])

        # Initialize intercept at log(n_t / n_c) (zero shift null).
        init = np.zeros(d + 1, dtype=float)
        init[-1] = float(np.log(tr_t_idx.size / tr_c_idx.size))
        w_ref = np.zeros(d + 1, dtype=float)
        w_ref[-1] = init[-1]

        coef, converged, n_iter = _newton_irls_logistic(
            X_aug, y_tr, l2_diag=l2_diag, w_ref=w_ref, init=init,
            max_iter=max_iter, tol=tol,
        )
        prior_ratio = float(tr_c_idx.size / tr_t_idx.size)
        fold_models.append({
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "weights": [float(v) for v in coef[:-1]],
            "bias": float(coef[-1]),
            "log_prior_ratio": float(np.log(prior_ratio)),
            "converged": bool(converged),
            "n_iter": int(n_iter),
        })

        # Out-of-fold log density ratio on calib_fit fold f.
        X_val_std = (Xc[val_c_idx] - mean) / std
        z_val = X_val_std @ coef[:-1] + float(coef[-1])
        oof_logits[val_c_idx] = z_val + float(np.log(prior_ratio))

    oof_weights = np.clip(np.exp(np.clip(oof_logits, -30.0, 30.0)), w_min_f, w_max_f)
    ess = effective_sample_size(oof_weights)
    tv = barber_tv_bound(oof_weights)

    return {
        "method": "newton_irls_density_ratio",
        "d": int(d),
        "l2": l2_f,
        "w_max": w_max_f,
        "w_min": w_min_f,
        "n_folds": int(k_folds),
        "seed": int(seed),
        "n_calib_fit": int(nc),
        "n_target_unlabeled": int(nt),
        "fold_models": fold_models,
        "oof_weights_calib_fit": oof_weights,
        "oof_n_eff": ess["n_eff"],
        "oof_n_eff_ratio": ess["n_eff_ratio"],
        "oof_tv_bound": tv,
    }


def predict_density_ratio(X, model: dict) -> np.ndarray:
    """Evaluate fitted cross-fitted density-ratio model out-of-sample on ``X``."""
    arr = _as_2d_array(X, name="X")
    if arr.shape[1] != int(model["d"]):
        raise ValueError(f"X dim {arr.shape[1]} mismatches fitted dim {model['d']}")
    fold_models = model["fold_models"]
    log_ratios = np.zeros(arr.shape[0], dtype=float)
    for fm in fold_models:
        mean = np.asarray(fm["mean"], dtype=float)
        std = np.asarray(fm["std"], dtype=float)
        w = np.asarray(fm["weights"], dtype=float)
        b = float(fm["bias"])
        lpr = float(fm["log_prior_ratio"])
        log_ratios += ((arr - mean) / std) @ w + b + lpr
    log_ratios /= float(len(fold_models))
    return np.clip(
        np.exp(np.clip(log_ratios, -30.0, 30.0)),
        float(model["w_min"]),
        float(model["w_max"]),
    )


# ---------------------------------------------------------------------------
# Pure-NumPy standardized K-means++ style clustering with silhouette selection
# ---------------------------------------------------------------------------

def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1)[None, :]
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def _kmeans_pp_single(X: np.ndarray, k: int, rng: np.random.Generator, max_iter: int = 100):
    n, d = X.shape
    centroids = np.empty((k, d), dtype=float)
    first = int(rng.integers(0, n))
    centroids[0] = X[first]
    min_d2 = np.sum((X - centroids[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(np.sum(min_d2))
        if total <= 1e-15:
            idx = int(rng.integers(0, n))
        else:
            probs = min_d2 / total
            idx = int(rng.choice(n, p=probs))
        centroids[c] = X[idx]
        d2_new = np.sum((X - centroids[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        d2 = _sq_dists(X, centroids)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            m = labels == c
            if np.any(m):
                centroids[c] = np.mean(X[m], axis=0)
            else:
                # Re-seed empty cluster to farthest point from current centroids.
                farthest = int(np.argmax(np.min(d2, axis=1)))
                centroids[c] = X[farthest]
    d2_final = _sq_dists(X, centroids)
    labels = np.argmin(d2_final, axis=1)
    inertia = float(np.sum(d2_final[np.arange(n), labels]))
    return centroids, labels, inertia


def _silhouette_score(X: np.ndarray, labels: np.ndarray, k: int, rng: np.random.Generator, max_n: int = 1500) -> float:
    n = X.shape[0]
    if k < 2 or n <= k:
        return -1.0
    if n > max_n:
        idx = rng.choice(n, size=max_n, replace=False)
        Xs = X[idx]
        ls = labels[idx]
    else:
        Xs = X
        ls = labels
    m = Xs.shape[0]
    dist = np.sqrt(_sq_dists(Xs, Xs))
    s_vals = np.zeros(m, dtype=float)
    counts = np.bincount(ls, minlength=k)
    for c in range(k):
        mask_c = ls == c
        nc = int(counts[c])
        if nc == 0:
            continue
        if nc == 1:
            s_vals[mask_c] = 0.0
            continue
        # Intra-cluster mean distance
        a_c = np.sum(dist[np.ix_(mask_c, mask_c)], axis=1) / float(nc - 1)
        b_c = np.full(nc, float("inf"), dtype=float)
        for other in range(k):
            if other == c or counts[other] == 0:
                continue
            mask_o = ls == other
            mean_o = np.mean(dist[np.ix_(mask_c, mask_o)], axis=1)
            b_c = np.minimum(b_c, mean_o)
        denom = np.maximum(a_c, b_c)
        s_vals[mask_c] = np.where(denom > 0.0, (b_c - a_c) / denom, 0.0)
    return float(np.mean(s_vals))


def fit_style_clusters(
    X_style_calib_fit,
    k_candidates=(4, 6),
    min_stratum_size: int = 250,
    seed: int = 0,
    n_init: int = 8,
    max_iter: int = 100,
    y_calib_fit=None,
    min_human_stratum_size: int | None = None,
) -> dict:
    """Fit standardized K-means++ style clusters on ``calib_fit`` with silhouette selection.

    Evaluates every ``k`` in ``k_candidates`` subject to every cluster having
    total size ``>= min_stratum_size`` (and, when ``y_calib_fit`` and
    ``min_human_stratum_size`` are supplied, every cluster having human-only
    ``y == 0`` count ``>= min_human_stratum_size`` so ``alpha=0.01`` Mondrian
    thresholds stay finite). Gracefully falls back to ``k = 1`` on small
    fixtures where no candidate meets the minimum stratum constraint.
    """
    X = _as_2d_array(X_style_calib_fit, name="X_style_calib_fit")
    n, d = X.shape
    y_arr = None
    if y_calib_fit is not None:
        y_arr = _as_binary_labels(y_calib_fit, n)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    X_std = (X - mean) / std

    rng = np.random.default_rng(seed)
    cands = sorted({int(k) for k in k_candidates if int(k) >= 1})
    if not cands:
        raise ValueError("k_candidates must contain at least one positive integer")

    eval_records: dict[int, dict] = {}
    valid_solutions: list[tuple[float, int, np.ndarray, np.ndarray, float]] = []

    for k in cands:
        if k > n:
            continue
        if k == 1:
            centroids = np.zeros((1, d), dtype=float)
            labels = np.zeros(n, dtype=int)
            inertia = float(np.sum(X_std * X_std))
            sil = 0.0
            min_sz = n
        else:
            best_c, best_l, best_inertia = None, None, float("inf")
            for _ in range(int(n_init)):
                c_try, l_try, in_try = _kmeans_pp_single(X_std, k, rng, max_iter=max_iter)
                if in_try < best_inertia:
                    best_c, best_l, best_inertia = c_try, l_try, in_try
            centroids, labels, inertia = best_c, best_l, best_inertia
            counts = np.bincount(labels, minlength=k)
            min_sz = int(counts.min())
            sil = _silhouette_score(X_std, labels, k, rng)

        min_human_sz = None
        human_ok = True
        if y_arr is not None:
            human_counts = np.bincount(labels[y_arr == 0], minlength=k)
            min_human_sz = int(human_counts.min())
            if min_human_stratum_size is not None:
                human_ok = min_human_sz >= int(min_human_stratum_size)

        meets_min = (min_sz >= int(min_stratum_size)) and human_ok
        eval_records[k] = {
            "silhouette": float(sil),
            "min_cluster_size": int(min_sz),
            "min_human_cluster_size": min_human_sz,
            "inertia": float(inertia),
            "valid": bool(meets_min),
        }
        if meets_min:
            valid_solutions.append((sil, k, centroids, labels, inertia))

    if valid_solutions:
        valid_solutions.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_sil, best_k, centroids, labels, inertia = valid_solutions[0]
        fallback = False
    else:
        # Graceful fallback to k = 1 when no candidate satisfies min_stratum_size.
        best_k = 1
        centroids = np.zeros((1, d), dtype=float)
        labels = np.zeros(n, dtype=int)
        inertia = float(np.sum(X_std * X_std))
        best_sil = 0.0
        fallback = True

    counts_final = np.bincount(labels, minlength=best_k)
    return {
        "method": "kmeans_pp_style_clusters",
        "k": int(best_k),
        "d": int(d),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "centroids": centroids.tolist(),
        "cluster_sizes": [int(v) for v in counts_final],
        "silhouette": float(best_sil),
        "inertia": float(inertia),
        "min_stratum_size": int(min_stratum_size),
        "fallback_to_k1": bool(fallback),
        "candidates": eval_records,
        "seed": int(seed),
    }


def assign_style_clusters(X_style, model: dict) -> np.ndarray:
    """Assign each row of ``X_style`` to its nearest fitted style cluster."""
    X = _as_2d_array(X_style, name="X_style")
    if X.shape[1] != int(model["d"]):
        raise ValueError(f"X_style dim {X.shape[1]} mismatches fitted dim {model['d']}")
    mean = np.asarray(model["mean"], dtype=float)
    std = np.asarray(model["std"], dtype=float)
    centroids = np.asarray(model["centroids"], dtype=float)
    X_std = (X - mean) / std
    d2 = _sq_dists(X_std, centroids)
    return np.argmin(d2, axis=1).astype(int)


# ---------------------------------------------------------------------------
# Zhu et al. (2505.05084) 1D token-length binned Mondrian baseline
# ---------------------------------------------------------------------------

class LengthBinnedMCP:
    """Zhu et al. (arXiv:2505.05084) 1D fixed-width token-length binned MCP baseline.

    Partitions texts by ``token_length // bin_width`` (default ``100`` tokens).
    In the default ``human_only=True`` mode (exact Zhu et al.), calibrates
    human nonconformity ``s = p(AI) = 1 - p(human)`` per length bin at level
    ``alpha`` and outputs forced binary predictions ``pred = (p(AI) > tau_b)``.
    """

    def __init__(self, bin_width: int = 100, fallback: str = "nearest"):
        if int(bin_width) < 1:
            raise ValueError("bin_width must be >= 1")
        if fallback not in ("nearest", "global"):
            raise ValueError("fallback must be 'nearest' or 'global'")
        self.bin_width = int(bin_width)
        self.fallback = fallback
        self.human_only_: bool = True
        self.alpha_: float = 0.01
        self.bin_thresholds_: dict[int, float] = {}
        self.bin_counts_: dict[int, int] = {}
        self.global_threshold_: float = float("inf")
        self._fitted: bool = False

    def _to_bins(self, token_lengths) -> np.ndarray:
        tl = np.asarray(token_lengths, dtype=float)
        if tl.ndim != 1 or tl.size == 0 or not np.all(np.isfinite(tl)):
            raise ValueError("token_lengths must be a non-empty finite 1-D array")
        return (np.maximum(0.0, tl) // float(self.bin_width)).astype(int)

    def fit(
        self,
        probs_conf,
        y_conf,
        token_lengths_conf,
        alpha: float = 0.01,
        human_only: bool = True,
    ) -> LengthBinnedMCP:
        p2 = _as_probs_2d(probs_conf)
        n = p2.shape[0]
        y = _as_binary_labels(y_conf, n)
        bins = self._to_bins(token_lengths_conf)
        if bins.shape[0] != n:
            raise ValueError("token_lengths_conf length mismatch")

        self.alpha_ = float(alpha)
        self.human_only_ = bool(human_only)
        if human_only:
            mask = y == 0
            if not np.any(mask):
                raise ValueError("LengthBinnedMCP(human_only=True) requires human (y=0) samples")
            scores = p2[mask, 1]
            cal_bins = bins[mask]
        else:
            scores = 1.0 - p2[np.arange(n), y]
            cal_bins = bins

        self.global_threshold_ = split_conformal_threshold(scores, alpha=self.alpha_)
        self.bin_thresholds_ = {}
        self.bin_counts_ = {}
        for b in np.unique(cal_bins):
            bi = int(b)
            m = cal_bins == bi
            self.bin_counts_[bi] = int(m.sum())
            self.bin_thresholds_[bi] = split_conformal_threshold(scores[m], alpha=self.alpha_)
        self._fitted = True
        return self

    def _lookup_tau(self, b: int) -> tuple[float, bool]:
        if b in self.bin_thresholds_:
            return self.bin_thresholds_[b], False
        if self.fallback == "nearest" and self.bin_thresholds_:
            nearest = min(self.bin_thresholds_.keys(), key=lambda k: (abs(k - b), k))
            return self.bin_thresholds_[nearest], True
        return self.global_threshold_, True

    def predict(self, probs_eval, token_lengths_eval) -> dict:
        if not self._fitted:
            raise RuntimeError("LengthBinnedMCP must be fitted before predict()")
        p2 = _as_probs_2d(probs_eval)
        n = p2.shape[0]
        bins = self._to_bins(token_lengths_eval)
        if bins.shape[0] != n:
            raise ValueError("token_lengths_eval length mismatch")

        taus = np.empty(n, dtype=float)
        unseen = np.zeros(n, dtype=bool)
        for i, b in enumerate(bins.tolist()):
            tau_b, was_unseen = self._lookup_tau(b)
            taus[i] = tau_b
            unseen[i] = was_unseen

        if self.human_only_:
            # Exact Zhu et al. (2505.05084): forced binary decision; human excluded iff p_ai > tau_b.
            pred = (p2[:, 1] > taus).astype(int)
            sets = np.column_stack([pred == 0, pred == 1])
            abstain = np.zeros(n, dtype=bool)
        else:
            sets = p2 >= (1.0 - taus[:, None])
            abstain = sets.sum(axis=1) != 1
            pred = np.where(abstain, -1, np.where(sets[:, 1], 1, 0)).astype(int)

        return {
            "sets": sets,
            "pred": pred,
            "abstain": abstain,
            "tau_per_sample": taus,
            "bins": bins,
            "unseen_bin_frac": float(np.mean(unseen)),
            "unbounded_frac": float(np.mean(np.isposinf(taus))),
        }


# ---------------------------------------------------------------------------
# Regularized Mahalanobis OOD abstention gate (H3b AURC baseline)
# ---------------------------------------------------------------------------

class MahalanobisOODGate:
    """Pure-NumPy regularized Mahalanobis OOD detector fitted on ``calib_fit``."""

    def __init__(self, reg: float = 1e-4):
        if not (np.isfinite(reg) and reg > 0.0):
            raise ValueError("reg must be positive finite")
        self.reg = float(reg)
        self.means_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.d_: int = 0
        self.threshold_: float | None = None

    def fit(self, X_calib_fit, y_calib_fit=None) -> MahalanobisOODGate:
        X = _as_2d_array(X_calib_fit, name="X_calib_fit")
        n, d = X.shape
        self.d_ = d
        if y_calib_fit is not None:
            y = _as_binary_labels(y_calib_fit, n)
            classes = np.unique(y)
            means = []
            centered_parts = []
            for c in classes:
                Xc = X[y == c]
                mu_c = np.mean(Xc, axis=0)
                means.append(mu_c)
                centered_parts.append(Xc - mu_c)
            self.means_ = np.vstack(means)
            centered = np.vstack(centered_parts)
        else:
            mu = np.mean(X, axis=0)
            self.means_ = mu[None, :]
            centered = X - mu

        cov = (centered.T @ centered) / float(max(n, 1))
        # Scale-aware Tikhonov regularization for numerical invertibility.
        trace_scale = float(np.trace(cov) / max(d, 1))
        eps = self.reg * max(trace_scale, 1.0)
        cov_reg = cov + eps * np.eye(d, dtype=float)
        self.precision_ = np.linalg.inv(cov_reg)
        return self

    def score_ood(self, X) -> np.ndarray:
        """Minimum Mahalanobis distance to fitted class centroid(s); higher = more OOD."""
        if self.means_ is None or self.precision_ is None:
            raise RuntimeError("MahalanobisOODGate must be fitted before scoring")
        arr = _as_2d_array(X, name="X")
        if arr.shape[1] != self.d_:
            raise ValueError(f"X dim {arr.shape[1]} mismatches fitted dim {self.d_}")
        dists = []
        for mu in self.means_:
            diff = arr - mu
            d2 = np.sum((diff @ self.precision_) * diff, axis=1)
            dists.append(np.sqrt(np.maximum(d2, 0.0)))
        return np.min(np.vstack(dists), axis=0)

    def confidence(self, X) -> np.ndarray:
        """In-distribution confidence ``-score_ood(X)`` (directly usable in :func:`parsec.metrics.aurc`)."""
        return -self.score_ood(X)

    def calibrate_threshold(self, X_calib_conf, alpha: float = 0.10) -> float:
        """Set OOD abstention threshold on ``calib_conf`` via finite-sample quantile."""
        scores = self.score_ood(X_calib_conf)
        self.threshold_ = split_conformal_threshold(scores, alpha=alpha)
        return self.threshold_

    def predict_abstain(self, X, threshold: float | None = None) -> np.ndarray:
        tau = self.threshold_ if threshold is None else float(threshold)
        if tau is None:
            raise RuntimeError("threshold not provided and calibrate_threshold() not called")
        return self.score_ood(X) > float(tau)


# ---------------------------------------------------------------------------
# Unified Composed SS-WCP (covers all 5 nested causal ablations)
# ---------------------------------------------------------------------------

class SSWCP:
    """Unified Composed Style-Stratified Weighted Conformal Predictor.

    Supports all 5 nested causal ablations via flags:
      * ``(False, False, False)``: Global clean Split Conformal (``K=1, w=1``)
      * ``(False, True,  False)``: Zhu et al. (2505.05084) 1D Length-Binned MCP
      * ``(True,  False, False)``: H3a ``SS-MCP`` (Style-Stratified Mondrian, ``w=1``)
      * ``(False, False, True )``: H3b ``PS-WCP`` (Cross-fitted Newton-IRLS WCP, ``K=1``)
      * ``(True,  False, True )``: Full Composed ``SS-WCP``
    """

    def __init__(
        self,
        use_style_mondrian: bool = True,
        use_length_mcp: bool = False,
        use_density_weights: bool = True,
        k_candidates: tuple[int, ...] = (4, 6, 8),
        min_stratum_size: int = 250,
        length_bin_width: int = 100,
        l2_ratio: float = 1.0,
        n_folds: int = 5,
        w_max: float = 10.0,
        seed: int = 0,
    ):
        if use_style_mondrian and use_length_mcp:
            raise ValueError("use_style_mondrian and use_length_mcp are mutually exclusive")
        self.use_style_mondrian = bool(use_style_mondrian)
        self.use_length_mcp = bool(use_length_mcp)
        self.use_density_weights = bool(use_density_weights)
        self.k_candidates = tuple(int(k) for k in k_candidates)
        self.min_stratum_size = int(min_stratum_size)
        self.length_bin_width = int(length_bin_width)
        self.l2_ratio = float(l2_ratio)
        self.n_folds = int(n_folds)
        self.w_max = float(w_max)
        self.seed = int(seed)

        self.style_model_: dict | None = None
        self.ratio_model_: dict | None = None
        self._structure_fitted: bool = False
        self._calibrated: bool = False

        # Calibration state (frozen strictly from calib_conf)
        self.alpha_: float = 0.10
        self.class_conditional_human_alpha_: float | None = None
        self.weights_conf_: np.ndarray | None = None
        self.n_eff_: float = float("nan")
        self.n_eff_ratio_: float = float("nan")
        self.tv_bound_: float = float("nan")
        self.n_conf_: int = 0
        self._stratum_state: dict[int, dict] = {}
        self._global_state: dict = {}

    @property
    def variant_name(self) -> str:
        if not self.use_style_mondrian and not self.use_length_mcp and not self.use_density_weights:
            return "global_split_conformal"
        if self.use_length_mcp and not self.use_density_weights:
            return "length_binned_mcp"
        if self.use_style_mondrian and not self.use_density_weights:
            return "ss_mcp"
        if not self.use_style_mondrian and not self.use_length_mcp and self.use_density_weights:
            return "ps_wcp"
        if self.use_style_mondrian and self.use_density_weights:
            return "ss_wcp"
        return "length_wcp"

    def fit_structure(
        self,
        X_style_fit=None,
        X_shift_fit=None,
        X_shift_unlabeled=None,
        token_lengths_fit=None,
    ) -> SSWCP:
        """Fit unsupervised style clusters and/or density-ratio weights strictly on ``calib_fit``."""
        del token_lengths_fit  # Fixed-width length bins require no fitting on calib_fit.
        if self.use_style_mondrian:
            if X_style_fit is None:
                raise ValueError("X_style_fit is required when use_style_mondrian=True")
            self.style_model_ = fit_style_clusters(
                X_style_fit,
                k_candidates=self.k_candidates,
                min_stratum_size=self.min_stratum_size,
                seed=self.seed,
            )
        else:
            self.style_model_ = None

        if self.use_density_weights:
            if X_shift_fit is None or X_shift_unlabeled is None:
                raise ValueError(
                    "X_shift_fit and X_shift_unlabeled are required when use_density_weights=True"
                )
            self.ratio_model_ = fit_density_ratio_irls(
                X_shift_fit,
                X_shift_unlabeled,
                l2=self.l2_ratio,
                n_folds=self.n_folds,
                w_max=self.w_max,
                seed=self.seed,
            )
        else:
            self.ratio_model_ = None

        self._structure_fitted = True
        self._calibrated = False
        return self

    def _assign_strata(self, n: int, X_style=None, token_lengths=None) -> np.ndarray:
        if self.use_style_mondrian:
            if self.style_model_ is None:
                raise RuntimeError("fit_structure() must be called before assigning style strata")
            if X_style is None:
                raise ValueError("X_style is required when use_style_mondrian=True")
            strata = assign_style_clusters(X_style, self.style_model_)
            if strata.shape[0] != n:
                raise ValueError("X_style rows mismatch probs length")
            return strata
        if self.use_length_mcp:
            if token_lengths is None:
                raise ValueError("token_lengths is required when use_length_mcp=True")
            tl = np.asarray(token_lengths, dtype=float)
            if tl.ndim != 1 or tl.shape[0] != n or not np.all(np.isfinite(tl)):
                raise ValueError("token_lengths must be a finite 1-D array matching probs length")
            return (np.maximum(0.0, tl) // float(self.length_bin_width)).astype(int)
        return np.zeros(n, dtype=int)

    def _compute_weights(self, n: int, X_shift=None) -> np.ndarray:
        if not self.use_density_weights:
            return np.ones(n, dtype=float)
        if self.ratio_model_ is None:
            raise RuntimeError("fit_structure() must be called before computing density weights")
        if X_shift is None:
            raise ValueError("X_shift is required when use_density_weights=True")
        w = predict_density_ratio(X_shift, self.ratio_model_)
        if w.shape[0] != n:
            raise ValueError("X_shift rows mismatch probs length")
        return w

    @staticmethod
    def _pack_weighted_scores(scores: np.ndarray, weights: np.ndarray, alpha: float) -> dict:
        if scores.size == 0:
            return {
                "scores_sorted": np.empty(0, dtype=float),
                "cum_w": np.empty(0, dtype=float),
                "w_sum": 0.0,
                "uniform_val": None,
                "nominal_tau": float("inf"),
                "n": 0,
            }
        order = np.argsort(scores, kind="mergesort")
        s_sorted = scores[order]
        w_sorted = weights[order]
        cum_w = np.cumsum(w_sorted)
        w_sum = float(cum_w[-1])
        uniform_val = float(w_sorted[0]) if (w_sorted[0] > 0.0 and np.all(w_sorted == w_sorted[0])) else None
        nominal_tau = weighted_conformal_threshold(
            scores, weights, test_weight=uniform_val if uniform_val is not None else 1.0, alpha=alpha
        )
        return {
            "scores_sorted": s_sorted,
            "cum_w": cum_w,
            "w_sum": w_sum,
            "uniform_val": uniform_val,
            "nominal_tau": float(nominal_tau),
            "n": int(scores.size),
        }

    def calibrate(
        self,
        probs_conf,
        y_conf,
        X_style_conf=None,
        X_shift_conf=None,
        token_lengths_conf=None,
        alpha: float = 0.10,
        class_conditional_human_alpha: float | None = None,
    ) -> SSWCP:
        """Compute frozen conformal quantiles strictly on ``calib_conf``."""
        if (self.use_style_mondrian or self.use_density_weights) and not self._structure_fitted:
            raise RuntimeError("fit_structure() must be called on calib_fit before calibrate()")
        p2 = _as_probs_2d(probs_conf)
        n = p2.shape[0]
        y = _as_binary_labels(y_conf, n)
        alpha_f = float(alpha)
        if not (np.isfinite(alpha_f) and 0.0 < alpha_f < 1.0):
            raise ValueError("alpha must be finite in (0, 1)")
        if class_conditional_human_alpha is not None:
            ha_f = float(class_conditional_human_alpha)
            if not (np.isfinite(ha_f) and 0.0 < ha_f < 1.0):
                raise ValueError("class_conditional_human_alpha must be finite in (0, 1)")
        else:
            ha_f = None

        strata = self._assign_strata(n, X_style=X_style_conf, token_lengths=token_lengths_conf)
        w_conf = self._compute_weights(n, X_shift=X_shift_conf)

        self.alpha_ = alpha_f
        self.class_conditional_human_alpha_ = ha_f
        self.weights_conf_ = w_conf
        self.n_conf_ = n
        ess = effective_sample_size(w_conf)
        self.n_eff_ = ess["n_eff"]
        self.n_eff_ratio_ = ess["n_eff_ratio"]
        self.tv_bound_ = barber_tv_bound(w_conf)

        scores_all = 1.0 - p2[np.arange(n), y]
        self._stratum_state = {}

        if ha_f is None:
            self._global_state = {"sym": self._pack_weighted_scores(scores_all, w_conf, alpha_f)}
            for s_id in np.unique(strata).tolist():
                m = strata == s_id
                self._stratum_state[int(s_id)] = {
                    "sym": self._pack_weighted_scores(scores_all[m], w_conf[m], alpha_f)
                }
        else:
            m0_all = y == 0
            m1_all = y == 1
            self._global_state = {
                "human": self._pack_weighted_scores(p2[m0_all, 1], w_conf[m0_all], ha_f),
                "ai": self._pack_weighted_scores(p2[m1_all, 0], w_conf[m1_all], alpha_f),
            }
            for s_id in np.unique(strata).tolist():
                ms = strata == s_id
                m0 = ms & m0_all
                m1 = ms & m1_all
                self._stratum_state[int(s_id)] = {
                    "human": self._pack_weighted_scores(p2[m0, 1], w_conf[m0], ha_f),
                    "ai": self._pack_weighted_scores(p2[m1, 0], w_conf[m1], alpha_f),
                }

        self._calibrated = True
        return self

    def _resolve_stratum_state(self, s_id: int) -> dict:
        if s_id in self._stratum_state:
            return self._stratum_state[s_id]
        if self.use_length_mcp and self._stratum_state:
            nearest = min(self._stratum_state.keys(), key=lambda k: (abs(k - s_id), k))
            return self._stratum_state[nearest]
        return self._global_state

    def predict(
        self,
        probs_eval,
        X_style_eval=None,
        X_shift_eval=None,
        token_lengths_eval=None,
    ) -> dict:
        """Predict conformal sets, abstention mask, and shift diagnostics on ``eval``."""
        if not self._calibrated:
            raise RuntimeError("calibrate() must be called before predict()")
        p2 = _as_probs_2d(probs_eval)
        n = p2.shape[0]
        strata = self._assign_strata(n, X_style=X_style_eval, token_lengths=token_lengths_eval)
        w_eval = self._compute_weights(n, X_shift=X_shift_eval)

        if self.class_conditional_human_alpha_ is None:
            tau_per_sample = np.empty(n, dtype=float)
            for s_id in np.unique(strata).tolist():
                idx = np.flatnonzero(strata == s_id)
                st = self._resolve_stratum_state(int(s_id))["sym"]
                tau_per_sample[idx] = _weighted_thresholds_batch(
                    st["scores_sorted"], st["cum_w"], st["w_sum"],
                    w_eval[idx], self.alpha_, uniform_val=st["uniform_val"],
                )
            sets = p2 >= (1.0 - tau_per_sample[:, None])
            abstain = sets.sum(axis=1) != 1
            pred = np.where(abstain, -1, np.where(sets[:, 1], 1, 0)).astype(int)
            out = {
                "sets": sets,
                "abstain": abstain,
                "pred": pred,
                "tau_per_sample": tau_per_sample,
                "strata": strata,
                "weights_conf": self.weights_conf_.copy(),
                "weights_eval": w_eval,
                "n_eff": float(self.n_eff_),
                "n_eff_ratio": float(self.n_eff_ratio_),
                "tv_bound": float(self.tv_bound_),
                "unbounded_frac": float(np.mean(np.isposinf(tau_per_sample))),
            }
            return out

        # Class-conditional Mondrian mode (H3a ESL FPR control)
        tau_human = np.empty(n, dtype=float)
        tau_ai = np.empty(n, dtype=float)
        for s_id in np.unique(strata).tolist():
            idx = np.flatnonzero(strata == s_id)
            st = self._resolve_stratum_state(int(s_id))
            st_h = st["human"]
            st_a = st["ai"]
            tau_human[idx] = _weighted_thresholds_batch(
                st_h["scores_sorted"], st_h["cum_w"], st_h["w_sum"],
                w_eval[idx], self.class_conditional_human_alpha_, uniform_val=st_h["uniform_val"],
            )
            tau_ai[idx] = _weighted_thresholds_batch(
                st_a["scores_sorted"], st_a["cum_w"], st_a["w_sum"],
                w_eval[idx], self.alpha_, uniform_val=st_a["uniform_val"],
            )
        inc_human = p2[:, 0] >= (1.0 - tau_human)
        inc_ai = p2[:, 1] >= (1.0 - tau_ai)
        sets = np.column_stack([inc_human, inc_ai])
        abstain = sets.sum(axis=1) != 1
        pred = np.where(abstain, -1, np.where(sets[:, 1], 1, 0)).astype(int)
        return {
            "sets": sets,
            "abstain": abstain,
            "pred": pred,
            "tau_per_sample": tau_human,
            "tau_ai_per_sample": tau_ai,
            "strata": strata,
            "weights_conf": self.weights_conf_.copy(),
            "weights_eval": w_eval,
            "n_eff": float(self.n_eff_),
            "n_eff_ratio": float(self.n_eff_ratio_),
            "tv_bound": float(self.tv_bound_),
            "unbounded_frac": float(np.mean(np.isposinf(tau_human) | np.isposinf(tau_ai))),
        }

    def to_json_summary(self) -> dict:
        """Wall-clock-free JSON-safe summary honoring ``{"tau": null, "tau_unbounded": true}``."""
        if not self._calibrated:
            raise RuntimeError("calibrate() must be called before to_json_summary()")
        strata_summary: dict[str, dict] = {}
        for s_id in sorted(self._stratum_state):
            st = self._stratum_state[s_id]
            if self.class_conditional_human_alpha_ is None:
                entry = encode_tau_json(st["sym"]["nominal_tau"])
                entry["n_conf"] = int(st["sym"]["n"])
            else:
                entry = {
                    "human": {**encode_tau_json(st["human"]["nominal_tau"]), "n_conf": int(st["human"]["n"])},
                    "ai": {**encode_tau_json(st["ai"]["nominal_tau"]), "n_conf": int(st["ai"]["n"])},
                }
            strata_summary[str(s_id)] = entry

        if self.class_conditional_human_alpha_ is None:
            global_tau = encode_tau_json(self._global_state["sym"]["nominal_tau"])
        else:
            global_tau = {
                "human": encode_tau_json(self._global_state["human"]["nominal_tau"]),
                "ai": encode_tau_json(self._global_state["ai"]["nominal_tau"]),
            }

        return {
            "variant": self.variant_name,
            "use_style_mondrian": self.use_style_mondrian,
            "use_length_mcp": self.use_length_mcp,
            "use_density_weights": self.use_density_weights,
            "alpha": float(self.alpha_),
            "class_conditional_human_alpha": self.class_conditional_human_alpha_,
            "n_conf": int(self.n_conf_),
            "n_strata": int(len(self._stratum_state)),
            "n_eff": float(self.n_eff_),
            "n_eff_ratio": float(self.n_eff_ratio_),
            "tv_bound": float(self.tv_bound_),
            "global_threshold": global_tau,
            "strata_thresholds": strata_summary,
        }
