"""Split-conformal prediction sets: the PARSEC abstention mechanism.

Primary methods: Vovk, Gammerman & Shafer, "Algorithmic Learning in a Random
World" (2005) for conformal prediction, and Angelopoulos & Bates, "A Gentle
Introduction to Conformal Prediction and Distribution-Free Uncertainty
Quantification" (2021) for the split-conformal procedure used here.

Procedure: on a held-out calibration split, score each example by the
nonconformity ``s = 1 - p(true class)``. The threshold ``tau`` is the
``ceil((n + 1)(1 - alpha)) / n`` quantile of those scores, with an infinite
threshold when the corrected rank is ``n + 1``. A test prediction
set contains every label with ``p_y >= 1 - tau``. Under exchangeability of
calibration and test data, the finite-sample guarantee is
``P(Y in C(X)) >= 1 - alpha`` with no distributional assumptions.

The head abstains exactly when the set size is not one (empty: nothing
plausible; multiple: genuinely ambiguous), which is what turns the guarantee
into deployed selective risk.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "nonconformity_scores",
    "split_conformal_threshold",
    "prediction_sets",
    "marginal_coverage",
    "mean_set_size",
    "abstain_from_sets",
]


def nonconformity_scores(probs, labels) -> np.ndarray:
    """Score ``s = 1 - p(true class)`` for integer class-index labels."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels)
    if p.ndim != 2 or y.shape != (p.shape[0],):
        raise ValueError("probs must be (n, C) and labels length-n class indices")
    if (y.dtype.kind not in "iu"
            or y.min() < 0 or y.max() >= p.shape[1]):
        raise ValueError("labels must be valid integer class indices")
    if not np.all(np.isfinite(p)) or p.min() < -1e-9:
        raise ValueError("probs must be finite and non-negative")
    row_sums = p.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError("probs rows must sum to 1")
    return 1.0 - p[np.arange(p.shape[0]), y]


def split_conformal_threshold(cal_scores, alpha: float = 0.1) -> float:
    """Finite-sample-corrected ``(1 - alpha)`` quantile of calibration scores.

    Uses level ``ceil((n + 1)(1 - alpha)) / n`` (the standard split-conformal
    correction), so the marginal coverage guarantee holds for finite ``n``.
    If the corrected rank is ``n + 1``, returns positive infinity: every
    label must be included. The unbounded-boundary check uses the exact
    supplied float; finite ranks retain the existing floating calculation.
    """
    s = np.asarray(cal_scores, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("cal_scores must be a non-empty 1-D array")
    if not np.all(np.isfinite(s)):
        raise ValueError("cal_scores must be finite")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    n = s.size
    # The rank exceeds n iff (n + 1) * alpha < 1. Compare exactly so
    # subtraction/product rounding cannot hide an unbounded quantile.
    numerator, denominator = float(alpha).as_integer_ratio()
    if (n + 1) * numerator < denominator:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(s)[k - 1])


def prediction_sets(probs, tau: float) -> np.ndarray:
    """Boolean ``(n, C)`` membership: label included iff ``p_y >= 1 - tau``.

    Positive infinity is the unbounded conformal threshold and includes all
    labels for valid probabilities. NaN and negative infinity are invalid.
    """
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2-D (n, C), got shape {p.shape}")
    if np.isnan(tau) or np.isneginf(tau):
        raise ValueError("tau must be finite or positive infinity")
    return p >= (1.0 - float(tau))


def marginal_coverage(sets, y_true) -> float:
    """Fraction of examples whose true label lies in the prediction set."""
    m = np.asarray(sets, dtype=bool)
    y = np.asarray(y_true)
    if m.ndim != 2 or y.shape != (m.shape[0],):
        raise ValueError("shapes must be sets (n, C) with length-n labels")
    if not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= m.shape[1]):
        raise ValueError("labels must be valid integer class indices")
    return float(m[np.arange(m.shape[0]), y].mean())


def mean_set_size(sets) -> float:
    """Mean prediction-set size (efficiency: smaller is more informative)."""
    m = np.asarray(sets, dtype=bool)
    if m.ndim != 2:
        raise ValueError("sets must be 2-D")
    return float(m.sum(axis=1).mean())


def abstain_from_sets(sets) -> np.ndarray:
    """Abstain mask: True wherever the set size is not exactly one."""
    m = np.asarray(sets, dtype=bool)
    if m.ndim != 2:
        raise ValueError("sets must be 2-D")
    return m.sum(axis=1) != 1
