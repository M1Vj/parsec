"""Temperature scaling fitted on a held-out split.

Primary method: Guo et al., "On Calibration of Modern Neural Networks"
(ICML 2017). A single scalar temperature ``T > 0`` rescales the logits,
``p = softmax(logits / T)``, fitted by minimising negative log-likelihood
on data the head was not trained on. ``T > 1`` softens overconfident heads,
``T < 1`` sharpens underconfident ones, and the argmax (hence accuracy) is
unchanged. The 1-D optimum is found by golden-section search on ``log T``,
so no optimiser dependency is needed. Binary ``(n,)`` logits use the
logistic (sigmoid) NLL; ``(n, C)`` logits use softmax cross-entropy.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "softmax",
    "sigmoid",
    "nll_loss",
    "fit_temperature",
    "apply_temperature",
    "calibrated_proba",
]


def softmax(logits) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    z = np.asarray(logits, dtype=float)
    if z.ndim != 2:
        raise ValueError(f"logits must be 2-D (n, C), got shape {z.shape}")
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sigmoid(logits) -> np.ndarray:
    """Numerically stable logistic sigmoid for 1-D binary logits."""
    z = np.asarray(logits, dtype=float)
    if z.ndim != 1:
        raise ValueError(f"binary logits must be 1-D, got shape {z.shape}")
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def nll_loss(logits, labels) -> float:
    """Mean negative log-likelihood of ``labels`` under ``logits``.

    ``labels`` are integer class indices for 2-D logits and 0/1 for 1-D logits.
    """
    y = np.asarray(labels)
    z = np.asarray(logits, dtype=float)
    if z.ndim == 2:
        if (y.shape != (z.shape[0],)
                or y.dtype.kind not in "iu"
                or y.min() < 0 or y.max() >= z.shape[1]):
            raise ValueError("labels must be integer class indices matching logits rows")
        # Stay in log space: softmax can underflow before the logarithm,
        # and an epsilon floor silently caps confidently wrong losses.
        shifted = z - z.max(axis=1, keepdims=True)
        losses = np.logaddexp.reduce(shifted, axis=1) - shifted[np.arange(z.shape[0]), y]
        if not np.all(np.isfinite(losses)):
            return float(losses.mean())
        with np.errstate(over="ignore"):
            mean_loss = losses.mean()
        if np.isinf(mean_loss):
            scale = losses.max()
            mean_loss = (losses / scale).mean() * scale
        return float(mean_loss)
    if z.ndim == 1:
        if y.shape != z.shape or not set(np.unique(y)).issubset({0, 1}):
            raise ValueError("binary labels must be 0/1 matching logits")
        # Work in logit space: sigmoid can round to 0/1, making the
        # probability-space expression infinite or 0 * log(0) = NaN.
        signed_logits = np.where(y == 1, -z, z)
        losses = np.logaddexp(0.0, signed_logits)
        if not np.all(np.isfinite(losses)):
            return float(losses.mean())
        # Keep the usual reduction (including subnormal rounding), but
        # recover if summing finite losses overflows before division.
        with np.errstate(over="ignore"):
            mean_loss = losses.mean()
        if np.isinf(mean_loss):
            scale = losses.max()
            mean_loss = (losses / scale).mean() * scale
        return float(mean_loss)
    raise ValueError(f"logits must be 1-D or 2-D, got shape {z.shape}")


def _scaled_nll(log_t: float, logits: np.ndarray, labels: np.ndarray) -> float:
    return nll_loss(logits / float(np.exp(log_t)), labels)


def fit_temperature(
    logits,
    labels,
    t_min: float = 0.05,
    t_max: float = 20.0,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> dict:
    """Fit the temperature on held-out logits by minimising NLL.

    Golden-section search on ``log T`` over ``[log(t_min), log(t_max)]``.
    ``fit`` must only ever see held-out (calibration-split) logits, never
    training logits. Returns the fitted ``temperature`` plus NLL before
    (``T = 1``) and after, so miscalibration improvement is auditable.
    Search bounds and tolerance must be finite; nonfinite controls raise
    ``ValueError`` before evaluating NLL. Finite tolerance and iteration-budget
    behavior is unchanged.
    """
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels)
    # Comparisons avoid coercing huge finite integers or extended floats to float64.
    if any(value != value or value == float("inf") or value == -float("inf")
           for value in (t_min, t_max, tol)):
        raise ValueError("temperature bounds and tolerance must be finite")
    if not 0 < t_min < t_max:
        raise ValueError("need 0 < t_min < t_max")
    nll_before = nll_loss(z, y)
    a, b = float(np.log(t_min)), float(np.log(t_max))
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = _scaled_nll(c, z, y), _scaled_nll(d, z, y)
    n_eval = 2
    it = 0
    while (b - a) > tol and it < max_iter:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _scaled_nll(c, z, y)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _scaled_nll(d, z, y)
        n_eval += 1
        it += 1
    temperature = float(np.exp((a + b) / 2.0))
    nll_after = nll_loss(z / temperature, y)
    return {
        "temperature": temperature,
        "nll_before": float(nll_before),
        "nll_after": float(nll_after),
        "nll_improvement": float(nll_before - nll_after),
        "converged": bool(it < max_iter),
        "n_eval": int(n_eval),
    }


def apply_temperature(logits, temperature: float) -> np.ndarray:
    """Rescale logits by ``temperature`` (``logits / T``), ``T = 1`` is identity."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be positive finite, got {temperature}")
    return np.asarray(logits, dtype=float) / float(temperature)


def calibrated_proba(logits, temperature: float) -> np.ndarray:
    """Class probabilities after temperature scaling (softmax or sigmoid)."""
    z = np.asarray(logits, dtype=float)
    scaled = apply_temperature(z, temperature)
    if scaled.ndim == 2:
        return softmax(scaled)
    if scaled.ndim == 1:
        return sigmoid(scaled)
    raise ValueError(f"logits must be 1-D or 2-D, got shape {z.shape}")
