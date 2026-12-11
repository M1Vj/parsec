"""Pure-NumPy post-hoc calibration suite for PARSEC Phase 2.

Every calibrator in this module is fitted strictly on a held-out calibration
fitting split (``calib_fit`` / ``calib_traj``) and never on training or
evaluation splits (and never on ``calib_conf``). All estimators use only
``numpy`` and the Python standard library.

Calibrators
-----------
* Platt / affine logistic scaling (:func:`fit_platt`, :func:`apply_platt`)
* Dirichlet calibration (:func:`fit_dirichlet`, :func:`apply_dirichlet`)
* Exact PAVA isotonic regression (:func:`fit_isotonic`, :func:`apply_isotonic`)
* Monotone-regularized logistic spline (:func:`fit_spline`, :func:`apply_spline`)
* Static Quantile-Adaptive Temperature Scaling (:func:`fit_static_qats`,
  :func:`apply_static_qats`, arXiv:2606.21749)
* Dose- & Quantile-Adaptive Temperature Scaling — D-QATS (:func:`fit_dqats`,
  :func:`apply_dqats`, :func:`predict_dose`, PARSEC Phase 2 H2)
"""

from __future__ import annotations

import numpy as np

from parsec.calibration import fit_temperature

__all__ = [
    "fit_platt",
    "apply_platt",
    "fit_dirichlet",
    "apply_dirichlet",
    "fit_isotonic",
    "apply_isotonic",
    "fit_spline",
    "apply_spline",
    "fit_static_qats",
    "apply_static_qats",
    "fit_dqats",
    "apply_dqats",
    "apply_dqats_with_diagnostics",
    "predict_dose",
]


# ---------------------------------------------------------------------------
# Internal helpers (numerically stable, pure NumPy)
# ---------------------------------------------------------------------------

def _as_binary_labels(y_true) -> np.ndarray:
    y = np.asarray(y_true)
    if y.ndim != 1 or y.size == 0:
        raise ValueError(f"y_true must be non-empty 1-D, got shape {y.shape}")
    uniq = np.unique(y)
    if not set(uniq.tolist()).issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"y_true must be binary 0/1, got values {uniq[:8]}")
    return y.astype(int)


def _as_1d_logits(logits, n: int | None = None) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    if z.ndim == 2 and z.shape[1] == 2:
        z = z[:, 1] - z[:, 0]
    elif z.ndim != 1:
        raise ValueError(f"logits must be (n,) or (n, 2), got shape {z.shape}")
    if z.size == 0:
        raise ValueError("logits must be non-empty")
    if n is not None and z.shape[0] != n:
        raise ValueError(f"logits length {z.shape[0]} mismatches y_true length {n}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite")
    return z


def _as_2d_features(X, n: int | None = None, name: str = "dose_features") -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty 1-D or 2-D, got shape {arr.shape}")
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{name} rows {arr.shape[0]} mismatch expected length {n}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _binary_nll(z: np.ndarray, y: np.ndarray) -> float:
    signed = np.where(y == 1, -z, z)
    return float(np.mean(np.logaddexp(0.0, signed)))


def _log_softmax_2d(logits_2d) -> np.ndarray:
    z = np.asarray(logits_2d, dtype=float)
    if z.ndim == 1:
        if z.size == 0 or not np.all(np.isfinite(z)):
            raise ValueError("logits must be non-empty and finite")
        log_p1 = -np.logaddexp(0.0, -z)
        log_p0 = -np.logaddexp(0.0, z)
        return np.column_stack([log_p0, log_p1])
    if z.ndim != 2 or z.shape[1] != 2 or z.shape[0] == 0:
        raise ValueError(f"logits_2d must have shape (n, 2), got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits_2d must be finite")
    m = np.max(z, axis=1, keepdims=True)
    shifted = z - m
    lse = np.logaddexp(shifted[:, 0], shifted[:, 1])[:, None]
    return shifted - lse


def _solve_damped(H: np.ndarray, g: np.ndarray) -> np.ndarray:
    d = H.shape[0]
    eye = np.eye(d, dtype=float)
    for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        try:
            return np.linalg.solve(H + jitter * eye, g)
        except np.linalg.LinAlgError:
            continue
    return np.linalg.lstsq(H + 1e-2 * eye, g, rcond=None)[0]


def _newton_irls_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2_diag: np.ndarray,
    w_ref: np.ndarray | None = None,
    init: np.ndarray | None = None,
    nonneg_mask: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[np.ndarray, bool, int]:
    """Damped Newton-IRLS for convex L2-regularized binary logistic regression.

    Minimizes ``mean(NLL(X @ w, y)) + 0.5 * sum(l2_diag * (w - w_ref)^2)``,
    optionally enforcing ``w[nonneg_mask] >= 0`` via projected Newton steps.
    """
    n, d = X.shape
    w_ref_arr = np.zeros(d, dtype=float) if w_ref is None else np.asarray(w_ref, dtype=float)
    w = w_ref_arr.copy() if init is None else np.asarray(init, dtype=float).copy()
    if nonneg_mask is not None:
        w[nonneg_mask] = np.maximum(w[nonneg_mask], 0.0)

    def obj(wv: np.ndarray) -> float:
        eta = X @ wv
        diff = wv - w_ref_arr
        return _binary_nll(eta, y) + 0.5 * float(np.sum(l2_diag * diff * diff))

    cur_obj = obj(w)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        eta = X @ w
        p = _sigmoid(eta)
        g = (X.T @ (p - y)) / float(n) + l2_diag * (w - w_ref_arr)

        if nonneg_mask is not None:
            active = nonneg_mask & (w <= 0.0) & (g > 0.0)
            eff_g = np.where(active, 0.0, g)
        else:
            active = np.zeros(d, dtype=bool)
            eff_g = g

        if float(np.max(np.abs(eff_g))) < tol:
            converged = True
            break

        w_irls = np.maximum(p * (1.0 - p), 1e-12)
        H = (X.T * w_irls) @ X / float(n) + np.diag(l2_diag)

        free = ~active
        step = np.zeros(d, dtype=float)
        if np.any(free):
            H_sub = H[np.ix_(free, free)]
            g_sub = g[free]
            step[free] = _solve_damped(H_sub, g_sub)

        # Ensure descent direction; fall back to negative gradient if needed.
        if float(np.dot(eff_g, step)) <= 0.0:
            step = eff_g.copy()

        alpha = 1.0
        accepted = False
        for _ in range(30):
            cand = w - alpha * step
            if nonneg_mask is not None:
                cand[nonneg_mask] = np.maximum(cand[nonneg_mask], 0.0)
            cand_obj = obj(cand)
            if np.isfinite(cand_obj) and cand_obj <= cur_obj - 1e-4 * alpha * float(np.dot(eff_g, w - cand)):
                w = cand
                cur_obj = cand_obj
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            converged = True
            break
        if float(np.max(np.abs(alpha * step))) < tol:
            converged = True
            break
    return w, converged, it


# ---------------------------------------------------------------------------
# 1. Platt / affine logistic calibration
# ---------------------------------------------------------------------------

def fit_platt(logits, y_true, l2: float = 1e-4) -> dict:
    """Fit convex L2-regularized Platt scaling ``sigmoid(a * z + b)``."""
    y = _as_binary_labels(y_true)
    z = _as_1d_logits(logits, y.shape[0])
    l2_f = float(l2)
    if not np.isfinite(l2_f) or l2_f < 0.0:
        raise ValueError(f"l2 must be finite and >= 0, got {l2!r}")
    X = np.column_stack([z, np.ones_like(z)])
    # Tiny intercept regularization keeps separable fixtures numerically bounded.
    l2_diag = np.array([l2_f, max(l2_f * 1e-4, 1e-10)], dtype=float)
    w_ref = np.array([1.0, 0.0], dtype=float)
    w, converged, n_iter = _newton_irls_logistic(X, y, l2_diag=l2_diag, w_ref=w_ref, init=w_ref)
    a, b = float(w[0]), float(w[1])
    nll_before = _binary_nll(z, y)
    nll_after = _binary_nll(a * z + b, y)
    return {
        "method": "platt",
        "a": a,
        "b": b,
        "l2": l2_f,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "converged": bool(converged),
        "n_iter": int(n_iter),
    }


def apply_platt(logits, params: dict) -> np.ndarray:
    """Apply fitted Platt parameters to produce calibrated P(y=1)."""
    z = _as_1d_logits(logits)
    a = float(params["a"])
    b = float(params["b"])
    return _sigmoid(a * z + b)


# ---------------------------------------------------------------------------
# 2. Dirichlet calibration (binary log-probability affine calibration)
# ---------------------------------------------------------------------------

def fit_dirichlet(logits_2d, y_true, l2: float = 1e-2) -> dict:
    """Fit binary Dirichlet calibration on log-probabilities via damped Newton-IRLS.

    In the binary setting, Dirichlet calibration (Kull et al., NeurIPS 2019)
    maps ``u = log_softmax(logits_2d)`` to log-odds ``w0 * u[:, 0] + w1 * u[:, 1] + b``,
    regularized toward the uncalibrated identity ``(w0=-1, w1=1, b=0)``.
    """
    y = _as_binary_labels(y_true)
    u = _log_softmax_2d(logits_2d)
    if u.shape[0] != y.shape[0]:
        raise ValueError(f"logits_2d rows {u.shape[0]} mismatch y_true length {y.shape[0]}")
    l2_f = float(l2)
    if not np.isfinite(l2_f) or l2_f < 0.0:
        raise ValueError(f"l2 must be finite and >= 0, got {l2!r}")
    X = np.column_stack([u[:, 0], u[:, 1], np.ones(u.shape[0], dtype=float)])
    w_ref = np.array([-1.0, 1.0, 0.0], dtype=float)
    l2_diag = np.array([l2_f, l2_f, max(l2_f * 1e-2, 1e-8)], dtype=float)
    w, converged, n_iter = _newton_irls_logistic(X, y, l2_diag=l2_diag, w_ref=w_ref, init=w_ref)
    z_before = u[:, 1] - u[:, 0]
    z_after = X @ w
    return {
        "method": "dirichlet",
        "weights": [float(w[0]), float(w[1])],
        "bias": float(w[2]),
        "l2": l2_f,
        "nll_before": _binary_nll(z_before, y),
        "nll_after": _binary_nll(z_after, y),
        "converged": bool(converged),
        "n_iter": int(n_iter),
    }


def apply_dirichlet(logits_2d, params: dict) -> np.ndarray:
    """Apply fitted binary Dirichlet calibration to produce P(y=1)."""
    u = _log_softmax_2d(logits_2d)
    w0, w1 = float(params["weights"][0]), float(params["weights"][1])
    b = float(params["bias"])
    return _sigmoid(w0 * u[:, 0] + w1 * u[:, 1] + b)


# ---------------------------------------------------------------------------
# 3. Exact PAVA Isotonic calibration
# ---------------------------------------------------------------------------

def fit_isotonic(scores, y_true) -> dict:
    """Fit exact O(n) Pool Adjacent Violators Algorithm (PAVA) after tie-grouped sort."""
    y = _as_binary_labels(y_true).astype(float)
    s = np.asarray(scores, dtype=float)
    if s.ndim == 2 and s.shape[1] == 2:
        s = s[:, 1] - s[:, 0]
    if s.ndim != 1 or s.shape[0] != y.shape[0]:
        raise ValueError(f"scores must be 1-D with length {y.shape[0]}, got shape {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Collapse ties first so equal scores share one block (order-invariant).
    change = np.flatnonzero(np.concatenate([[True], s_sorted[1:] != s_sorted[:-1], [True]]))
    # Stack entries: [y_sum, weight, x_min, x_max]
    blocks: list[list[float]] = []
    for start, end in zip(change[:-1], change[1:]):
        x_val = float(s_sorted[start])
        w = float(end - start)
        y_sum = float(np.sum(y_sorted[start:end]))
        blocks.append([y_sum, w, x_val, x_val])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean > curr_mean:
                curr = blocks.pop()
                blocks[-1][0] += curr[0]
                blocks[-1][1] += curr[1]
                blocks[-1][3] = curr[3]
            else:
                break

    x_knots: list[float] = []
    y_knots: list[float] = []
    for y_sum, w, x_min, x_max in blocks:
        val = float(np.clip(y_sum / w, 0.0, 1.0))
        x_knots.append(x_min)
        y_knots.append(val)
        if x_max > x_min:
            x_knots.append(x_max)
            y_knots.append(val)

    return {
        "method": "isotonic",
        "x_knots": x_knots,
        "y_knots": y_knots,
        "n_blocks": int(len(blocks)),
    }


def apply_isotonic(scores, params: dict) -> np.ndarray:
    """Apply fitted PAVA isotonic calibrator with piecewise-linear interpolation."""
    s = np.asarray(scores, dtype=float)
    if s.ndim == 2 and s.shape[1] == 2:
        s = s[:, 1] - s[:, 0]
    if s.ndim != 1 or s.size == 0 or not np.all(np.isfinite(s)):
        raise ValueError("scores must be non-empty finite 1-D array")
    x_knots = np.asarray(params["x_knots"], dtype=float)
    y_knots = np.asarray(params["y_knots"], dtype=float)
    return np.clip(np.interp(s, x_knots, y_knots, left=y_knots[0], right=y_knots[-1]), 0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Monotone-regularized piecewise logistic spline calibration
# ---------------------------------------------------------------------------

def _spline_interval_basis(z_std: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Piecewise-linear interval basis whose non-negative weights guarantee monotonicity."""
    m = knots.size
    if m == 0:
        return np.column_stack([np.ones_like(z_std), z_std])
    cols = [np.ones_like(z_std)]
    cols.append(np.minimum(z_std, knots[0]))
    for j in range(m - 1):
        cols.append(np.clip(z_std, knots[j], knots[j + 1]) - knots[j])
    cols.append(np.maximum(z_std - knots[-1], 0.0))
    return np.column_stack(cols)


def fit_spline(logits, y_true, n_knots: int = 6, l2: float = 1e-2) -> dict:
    """Fit monotone-regularized piecewise-linear logistic spline via projected Newton-IRLS."""
    y = _as_binary_labels(y_true)
    z = _as_1d_logits(logits, y.shape[0])
    if n_knots < 1:
        raise ValueError("n_knots must be >= 1")
    l2_f = float(l2)
    if not np.isfinite(l2_f) or l2_f < 0.0:
        raise ValueError(f"l2 must be finite and >= 0, got {l2!r}")

    z_mean = float(np.mean(z))
    z_scale = float(np.std(z))
    if z_scale < 1e-8:
        z_scale = 1.0
    z_std = (z - z_mean) / z_scale

    qs = np.linspace(0.05, 0.95, int(n_knots))
    knots = np.unique(np.quantile(z_std, qs))
    X = _spline_interval_basis(z_std, knots)
    d = X.shape[1]

    # Warm-start and regularize toward Platt-calibrated linear slope so large l2
    # shrinks cleanly toward calibrated Platt scaling rather than raw overconfident logits.
    platt_ref = fit_platt(z, y, l2=max(l2_f * 1e-2, 1e-4))
    slope_ref = max(float(platt_ref["a"]) * z_scale, 0.0)
    intercept_ref = float(platt_ref["b"]) + float(platt_ref["a"]) * z_mean
    w_ref = np.full(d, slope_ref, dtype=float)
    w_ref[0] = intercept_ref
    l2_diag = np.full(d, l2_f, dtype=float)
    l2_diag[0] = max(l2_f * 1e-4, 1e-10)
    nonneg_mask = np.ones(d, dtype=bool)
    nonneg_mask[0] = False

    w, converged, n_iter = _newton_irls_logistic(
        X, y, l2_diag=l2_diag, w_ref=w_ref, init=w_ref, nonneg_mask=nonneg_mask
    )
    return {
        "method": "spline",
        "z_mean": z_mean,
        "z_scale": z_scale,
        "knots": [float(k) for k in knots],
        "weights": [float(v) for v in w],
        "n_knots": int(knots.size),
        "l2": l2_f,
        "nll_before": _binary_nll(z, y),
        "nll_after": _binary_nll(X @ w, y),
        "converged": bool(converged),
        "n_iter": int(n_iter),
    }


def apply_spline(logits, params: dict) -> np.ndarray:
    """Apply fitted monotone logistic spline calibrator to produce P(y=1)."""
    z = _as_1d_logits(logits)
    z_std = (z - float(params["z_mean"])) / float(params["z_scale"])
    knots = np.asarray(params["knots"], dtype=float)
    w = np.asarray(params["weights"], dtype=float)
    X = _spline_interval_basis(z_std, knots)
    return _sigmoid(X @ w)


# ---------------------------------------------------------------------------
# 5. Static Quantile-Adaptive Temperature Scaling (QATS, arXiv:2606.21749)
# ---------------------------------------------------------------------------

def _quantile_centers(abs_z: np.ndarray, n_quantiles: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.quantile(abs_z, np.linspace(0.0, 1.0, int(n_quantiles) + 1))
    centers = []
    for q in range(int(n_quantiles)):
        lo, hi = edges[q], edges[q + 1]
        if q == int(n_quantiles) - 1:
            m = (abs_z >= lo) & (abs_z <= hi)
        else:
            m = (abs_z >= lo) & (abs_z < hi)
        if np.any(m):
            centers.append(float(np.median(abs_z[m])))
        else:
            centers.append(float(0.5 * (lo + hi)))
    # Ensure strictly increasing unique centers.
    uniq_centers = [centers[0]]
    for c in centers[1:]:
        if c > uniq_centers[-1] + 1e-12:
            uniq_centers.append(c)
    return np.asarray(uniq_centers, dtype=float), np.asarray(edges, dtype=float)


def _hat_basis(abs_z: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Piecewise-linear hat interpolation weights over sorted bin centers (row sums = 1)."""
    n = abs_z.shape[0]
    q = centers.shape[0]
    B = np.zeros((n, q), dtype=float)
    if q == 1:
        B[:, 0] = 1.0
        return B
    left = abs_z <= centers[0]
    right = abs_z >= centers[-1]
    B[left, 0] = 1.0
    B[right, q - 1] = 1.0
    mid = ~(left | right)
    if np.any(mid):
        zm = abs_z[mid]
        idx = np.clip(np.searchsorted(centers, zm, side="right") - 1, 0, q - 2)
        c0 = centers[idx]
        c1 = centers[idx + 1]
        t = (zm - c0) / np.maximum(c1 - c0, 1e-12)
        rows = np.flatnonzero(mid)
        B[rows, idx] = 1.0 - t
        B[rows, idx + 1] = t
    return B


def _fit_log_temp_model(
    z: np.ndarray,
    y: np.ndarray,
    Phi: np.ndarray,
    theta_init: np.ndarray,
    theta_ref: np.ndarray,
    l2_diag: np.ndarray,
    log_t_min: float,
    log_t_max: float,
    box_mask: np.ndarray | None = None,
    max_iter: int = 80,
    tol: float = 1e-7,
) -> tuple[np.ndarray, bool, int]:
    """Damped Gauss-Newton/Newton solver for ``log T(x) = clip(Phi @ theta, [lo, hi])``."""
    n = z.shape[0]
    theta = theta_init.astype(float).copy()
    if box_mask is not None:
        theta[box_mask] = np.clip(theta[box_mask], log_t_min, log_t_max)

    def objective(th: np.ndarray) -> float:
        u = np.clip(Phi @ th, log_t_min, log_t_max)
        a = z * np.exp(-u)
        diff = th - theta_ref
        return _binary_nll(a, y) + 0.5 * float(np.sum(l2_diag * diff * diff))

    cur_obj = objective(theta)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        u_raw = Phi @ theta
        u = np.clip(u_raw, log_t_min, log_t_max)
        inside = ((u_raw > log_t_min) & (u_raw < log_t_max)).astype(float)
        a = z * np.exp(-u)
        p = _sigmoid(a)
        err = p - y
        # d ell / d u = -(p - y) * a
        g_u = -err * a * inside
        g = (Phi.T @ g_u) / float(n) + l2_diag * (theta - theta_ref)

        if float(np.max(np.abs(g))) < tol:
            converged = True
            break

        # Positive-definite curvature weight combining exact Hessian & Gauss-Newton floor.
        gn_w = p * (1.0 - p) * (a * a)
        exact_w = gn_w + err * a
        curv = np.maximum(exact_w, 0.5 * gn_w) * inside + 1e-8
        H = (Phi.T * curv) @ Phi / float(n) + np.diag(l2_diag)

        step = _solve_damped(H, g)
        if float(np.dot(g, step)) <= 0.0:
            step = g.copy()

        alpha = 1.0
        accepted = False
        for _ in range(30):
            cand = theta - alpha * step
            if box_mask is not None:
                cand[box_mask] = np.clip(cand[box_mask], log_t_min, log_t_max)
            cand_obj = objective(cand)
            if np.isfinite(cand_obj) and cand_obj < cur_obj - 1e-8 * alpha * float(np.dot(g, theta - cand)):
                theta = cand
                cur_obj = cand_obj
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            converged = True
            break
        if float(np.max(np.abs(alpha * step))) < tol:
            converged = True
            break
    return theta, converged, it


def fit_static_qats(
    logits,
    y_true,
    n_quantiles: int = 5,
    t_min: float = 0.05,
    t_max: float = 20.0,
    l2: float = 1e-2,
) -> dict:
    """Fit Quantile-Adaptive Temperature Scaling (without dose) on ``calib_fit``.

    Partitions ``|logits|`` into ``n_quantiles`` bins and fits smoothly
    interpolated per-quantile log-temperatures minimizing regularized binary NLL.
    """
    y = _as_binary_labels(y_true)
    z = _as_1d_logits(logits, y.shape[0])
    if n_quantiles < 1:
        raise ValueError("n_quantiles must be >= 1")
    if not (np.isfinite(t_min) and np.isfinite(t_max) and 0.0 < t_min < t_max):
        raise ValueError("need finite 0 < t_min < t_max")
    l2_f = float(l2)
    if not np.isfinite(l2_f) or l2_f < 0.0:
        raise ValueError(f"l2 must be finite and >= 0, got {l2!r}")

    global_fit = fit_temperature(z, y, t_min=t_min, t_max=t_max)
    log_t_global = float(np.log(global_fit["temperature"]))
    log_t_min, log_t_max = float(np.log(t_min)), float(np.log(t_max))

    abs_z = np.abs(z)
    centers, edges = _quantile_centers(abs_z, n_quantiles)
    B = _hat_basis(abs_z, centers)
    q = centers.shape[0]
    theta_ref = np.full(q, log_t_global, dtype=float)
    l2_diag = np.full(q, l2_f, dtype=float)
    box_mask = np.ones(q, dtype=bool)

    theta, converged, n_iter = _fit_log_temp_model(
        z, y, B,
        theta_init=theta_ref,
        theta_ref=theta_ref,
        l2_diag=l2_diag,
        log_t_min=log_t_min,
        log_t_max=log_t_max,
        box_mask=box_mask,
    )
    u = np.clip(B @ theta, log_t_min, log_t_max)
    nll_after = _binary_nll(z * np.exp(-u), y)
    return {
        "method": "static_qats",
        "centers": [float(c) for c in centers],
        "edges": [float(e) for e in edges],
        "log_temps": [float(v) for v in theta],
        "temperatures": [float(np.exp(v)) for v in theta],
        "global_temperature": float(global_fit["temperature"]),
        "t_min": float(t_min),
        "t_max": float(t_max),
        "l2": l2_f,
        "nll_before": _binary_nll(z, y),
        "nll_global_temp": float(global_fit["nll_after"]),
        "nll_after": nll_after,
        "converged": bool(converged),
        "n_iter": int(n_iter),
    }


def apply_static_qats(logits, params: dict) -> np.ndarray:
    """Apply fitted static QATS parameters to produce calibrated P(y=1)."""
    z = _as_1d_logits(logits)
    centers = np.asarray(params["centers"], dtype=float)
    log_temps = np.asarray(params["log_temps"], dtype=float)
    log_t_min = float(np.log(params["t_min"]))
    log_t_max = float(np.log(params["t_max"]))
    B = _hat_basis(np.abs(z), centers)
    u = np.clip(B @ log_temps, log_t_min, log_t_max)
    return _sigmoid(z * np.exp(-u))


# ---------------------------------------------------------------------------
# 6. Dose- & Quantile-Adaptive Temperature Scaling (D-QATS, PARSEC Phase 2 H2)
# ---------------------------------------------------------------------------

def predict_dose(dose_features, params: dict) -> np.ndarray:
    """Predict estimated paraphrase dose/shift score ``d_hat(x)`` from fitted D-QATS."""
    X = _as_2d_features(dose_features, name="dose_features")
    feat_mean = np.asarray(params["feat_mean"], dtype=float)
    feat_std = np.asarray(params["feat_std"], dtype=float)
    if X.shape[1] != feat_mean.shape[0]:
        raise ValueError(
            f"dose_features dim {X.shape[1]} mismatches fitted dim {feat_mean.shape[0]}"
        )
    X_std = (X - feat_mean) / feat_std
    if params["dose_mode"] == "ridge":
        w = np.asarray(params["dose_weights"], dtype=float)
        b = float(params["dose_bias"])
        return X_std @ w + b
    return np.sqrt(np.mean(X_std * X_std, axis=1))


def fit_dqats(
    logits,
    y_true,
    dose_features,
    dose_targets=None,
    n_quantiles: int = 5,
    l2_dose: float = 1.0,
    l2_temp: float = 1e-2,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> dict:
    """Fit Dose- & Quantile-Adaptive Temperature Scaling (D-QATS) on ``calib_fit``.

    1. Standardizes ``dose_features`` (strictly structural/rhythm features).
    2. Fits an L2-regularized ridge dose regressor ``d_hat(x)`` on
       ``(dose_features, dose_targets)``, or an unsupervised standardized L2
       shift score when ``dose_targets`` is ``None``.
    3. Models ``log T(x) = beta_q(|z|) + gamma * d_norm(x) + delta * d_norm(x)^2``
       via damped Newton/Gauss-Newton minimizing regularized binary NLL so
       probabilities decay smoothly toward 0.5 near detectability half-life ``k*``.
    """
    y = _as_binary_labels(y_true)
    z = _as_1d_logits(logits, y.shape[0])
    X = _as_2d_features(dose_features, n=y.shape[0], name="dose_features")
    if n_quantiles < 1:
        raise ValueError("n_quantiles must be >= 1")
    if not (np.isfinite(t_min) and np.isfinite(t_max) and 0.0 < t_min < t_max):
        raise ValueError("need finite 0 < t_min < t_max")
    l2_dose_f = float(l2_dose)
    l2_temp_f = float(l2_temp)
    if not (np.isfinite(l2_dose_f) and l2_dose_f >= 0.0 and np.isfinite(l2_temp_f) and l2_temp_f >= 0.0):
        raise ValueError("l2_dose and l2_temp must be finite and >= 0")

    n, d = X.shape
    feat_mean = np.mean(X, axis=0)
    feat_std = np.std(X, axis=0)
    feat_std = np.where(feat_std < 1e-8, 1.0, feat_std)
    X_std = (X - feat_mean) / feat_std

    if dose_targets is not None:
        t = np.asarray(dose_targets, dtype=float)
        if t.ndim != 1 or t.shape[0] != n or not np.all(np.isfinite(t)):
            raise ValueError("dose_targets must be a finite 1-D array matching logits length")
        X_aug = np.column_stack([X_std, np.ones(n, dtype=float)])
        reg = np.diag([l2_dose_f] * d + [0.0])
        A = (X_aug.T @ X_aug) / float(n) + reg
        rhs = (X_aug.T @ t) / float(n)
        coef = _solve_damped(A, rhs)
        dose_weights = coef[:-1]
        dose_bias = float(coef[-1])
        d_hat = X_std @ dose_weights + dose_bias
        dose_mode = "ridge"
    else:
        dose_weights = np.zeros(d, dtype=float)
        dose_bias = 0.0
        d_hat = np.sqrt(np.mean(X_std * X_std, axis=1))
        dose_mode = "unsupervised"

    d_mean = float(np.mean(d_hat))
    d_scale = float(np.std(d_hat))
    if d_scale < 1e-8:
        d_scale = 1.0
    d_norm = np.clip((d_hat - d_mean) / d_scale, -5.0, 5.0)

    # Warm-start from static QATS so D-QATS strictly improves or matches static QATS on calib_fit.
    static_fit = fit_static_qats(
        z, y, n_quantiles=n_quantiles, t_min=t_min, t_max=t_max, l2=l2_temp_f
    )
    centers = np.asarray(static_fit["centers"], dtype=float)
    q = centers.shape[0]
    B = _hat_basis(np.abs(z), centers)
    Phi = np.column_stack([B, d_norm, d_norm * d_norm])

    log_t_min, log_t_max = float(np.log(t_min)), float(np.log(t_max))
    theta_init = np.concatenate([np.asarray(static_fit["log_temps"], dtype=float), [0.0, 0.0]])
    theta_ref = np.concatenate([
        np.full(q, float(np.log(static_fit["global_temperature"])), dtype=float),
        [0.0, 0.0],
    ])
    l2_diag = np.full(q + 2, l2_temp_f, dtype=float)
    box_mask = np.zeros(q + 2, dtype=bool)
    box_mask[:q] = True

    theta, converged, n_iter = _fit_log_temp_model(
        z, y, Phi,
        theta_init=theta_init,
        theta_ref=theta_ref,
        l2_diag=l2_diag,
        log_t_min=log_t_min,
        log_t_max=log_t_max,
        box_mask=box_mask,
    )
    u = np.clip(Phi @ theta, log_t_min, log_t_max)
    nll_after = _binary_nll(z * np.exp(-u), y)

    return {
        "method": "dqats",
        "dose_mode": dose_mode,
        "feat_mean": [float(v) for v in feat_mean],
        "feat_std": [float(v) for v in feat_std],
        "dose_weights": [float(v) for v in dose_weights],
        "dose_bias": dose_bias,
        "d_mean": d_mean,
        "d_scale": d_scale,
        "centers": [float(c) for c in centers],
        "edges": list(static_fit["edges"]),
        "log_temps": [float(v) for v in theta[:q]],
        "gamma": float(theta[q]),
        "delta": float(theta[q + 1]),
        "global_temperature": float(static_fit["global_temperature"]),
        "t_min": float(t_min),
        "t_max": float(t_max),
        "l2_dose": l2_dose_f,
        "l2_temp": l2_temp_f,
        "nll_before": _binary_nll(z, y),
        "nll_static_qats": float(static_fit["nll_after"]),
        "nll_after": nll_after,
        "converged": bool(converged),
        "n_iter": int(n_iter),
    }


def apply_dqats_with_diagnostics(logits, dose_features, params: dict) -> dict:
    """Apply fitted D-QATS and return calibrated probabilities, ``d_hat``, and ``temperatures``."""
    z = _as_1d_logits(logits)
    d_hat = predict_dose(dose_features, params)
    if d_hat.shape[0] != z.shape[0]:
        raise ValueError(f"dose_features rows {d_hat.shape[0]} mismatch logits length {z.shape[0]}")
    d_norm = np.clip((d_hat - float(params["d_mean"])) / float(params["d_scale"]), -5.0, 5.0)
    centers = np.asarray(params["centers"], dtype=float)
    B = _hat_basis(np.abs(z), centers)
    theta = np.concatenate([
        np.asarray(params["log_temps"], dtype=float),
        [float(params["gamma"]), float(params["delta"])],
    ])
    Phi = np.column_stack([B, d_norm, d_norm * d_norm])
    log_t_min = float(np.log(params["t_min"]))
    log_t_max = float(np.log(params["t_max"]))
    u = np.clip(Phi @ theta, log_t_min, log_t_max)
    temps = np.exp(u)
    probs = _sigmoid(z / temps)
    return {
        "probs": probs,
        "d_hat": d_hat,
        "temperatures": temps,
    }


def apply_dqats(logits, dose_features, params: dict) -> np.ndarray:
    """Apply fitted D-QATS to produce calibrated P(y=1)."""
    return apply_dqats_with_diagnostics(logits, dose_features, params)["probs"]
