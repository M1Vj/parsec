"""Decision-head evaluation metrics for PARSEC.

Primary methods
---------------
* Expected calibration error (ECE): the binned estimator of Guo et al.,
  "On Calibration of Modern Neural Networks" (ICML 2017).
* Debiased ECE: per-bin bias correction following Kumar, Liang & Ma,
  "Verified Uncertainty Calibration" (NeurIPS 2019) and Roelofs et al.,
  "Mitigating Bias in Calibration Error Estimation" (AISTATS 2022). The
  squared bin gap ``(acc - conf)^2`` is shrunk by the binomial sampling
  variance ``acc * (1 - acc) / n_bin`` of the empirical bin accuracy before
  the square root is taken, then averaged with bin-mass weights.
* Brier score and its Murphy decomposition: Murphy, "A New Vector Partition
  of the Mean Probability Score" (1973):
  ``Brier = reliability - resolution + uncertainty``.
* Selective risk / coverage at a fixed false-positive rate: the
  risk-coverage formalism of Geifman & El-Yaniv, "Selective Classification
  for Deep Neural Networks" (NeurIPS 2017). The detection threshold is set
  from the empirical ROC so that the empirical FPR is at most the
  caller-chosen target (primary operating point 0.01, secondary 0.05).
* AUPRC: average-precision summation (Davis & Goadrich, ICML 2006); AUROC:
  grouped-trapezoid ROC area (equivalent to the Mann-Whitney statistic).

Only ``numpy`` is required.
"""

from __future__ import annotations

import math
from operator import index

import numpy as np

__all__ = [
    "calibration_table",
    "expected_calibration_error",
    "brier_score",
    "brier_decomposition",
    "threshold_at_fpr",
    "selective_risk_coverage",
    "coverage_accuracy_curve",
    "average_precision",
    "auroc",
]


def _as_binary_labels(y_true) -> np.ndarray:
    y = np.asarray(y_true)
    if y.ndim != 1:
        raise ValueError(f"y_true must be 1-D, got shape {y.shape}")
    uniq = np.unique(y)
    if not set(np.unique(uniq)).issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"y_true must be binary 0/1, got values {uniq[:8]}")
    return y.astype(int)


def _as_probs(y_prob, n: int) -> np.ndarray:
    p = np.asarray(y_prob, dtype=float)
    if p.ndim != 1 or p.shape[0] != n:
        raise ValueError(f"y_prob must be 1-D with length {n}, got shape {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("y_prob must be finite")
    if p.min() < -1e-9 or p.max() > 1 + 1e-9:
        raise ValueError("y_prob must lie in [0, 1]")
    return np.clip(p, 0.0, 1.0)


def calibration_table(y_true, y_prob, n_bins: int = 15, strategy: str = "equal-width") -> dict:
    """Per-bin accuracy and confidence for reliability diagrams and ECE.

    Equal-width bins partition [0, 1] into ``n_bins`` intervals; equal-mass
    bins use probability quantiles so every bin holds ~n/n_bins samples.
    Empty bins are dropped from the returned table.
    """
    y = _as_binary_labels(y_true)
    p = _as_probs(y_prob, y.shape[0])
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if strategy == "equal-width":
        n_bins = index(n_bins)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    elif strategy == "equal-mass":
        n_bins = index(n_bins)
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(p, qs)
        edges[0], edges[-1] = 0.0, 1.0
        idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    else:
        raise ValueError(f"unknown strategy {strategy!r}; use 'equal-width' or 'equal-mass'")
    counts, acc, conf = [], [], []
    lo, hi = [], []
    for b in range(n_bins):
        m = idx == b
        n_b = int(m.sum())
        if n_b == 0:
            continue
        counts.append(n_b)
        acc.append(float(y[m].mean()))
        conf.append(float(p[m].mean()))
        lo.append(float(edges[b]))
        hi.append(float(edges[b + 1]))
    return {
        "counts": np.array(counts),
        "accuracy": np.array(acc),
        "confidence": np.array(conf),
        "bin_lo": np.array(lo),
        "bin_hi": np.array(hi),
        "n": int(y.shape[0]),
        "n_bins": int(n_bins),
        "strategy": strategy,
    }


def expected_calibration_error(
    y_true, y_prob, n_bins: int = 15, strategy: str = "equal-width", debias: bool = True
) -> float:
    """Debiased (default) or classical binned expected calibration error.

    Classical ECE (Guo et al., 2017) is ``sum_b (n_b / n) |acc_b - conf_b|``.
    The debiased variant (Kumar et al., 2019; Roelofs et al., 2022) corrects
    each bin for the sampling noise of its empirical accuracy::

        ECE_db = sum_b (n_b / n) * sqrt(max((acc_b - conf_b)^2
                                            - acc_b * (1 - acc_b) / n_b, 0))

    For a perfectly calibrated predictor the squared gap equals its sampling
    variance in expectation, so the debiased estimate concentrates near zero
    instead of the ``~1/sqrt(n_bin)`` floor of the classical estimator.
    """
    tab = calibration_table(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    n = tab["n"]
    if n == 0:
        raise ValueError("empty input")
    w = tab["counts"] / n
    gap = np.abs(tab["accuracy"] - tab["confidence"])
    if not debias:
        return float(np.sum(w * gap))
    var = tab["accuracy"] * (1.0 - tab["accuracy"]) / tab["counts"]
    adj = np.sqrt(np.maximum(gap**2 - var, 0.0))
    return float(np.sum(w * adj))


def brier_score(y_true, y_prob) -> float:
    """Mean squared error between predicted probabilities and 0/1 labels."""
    y = _as_binary_labels(y_true)
    p = _as_probs(y_prob, y.shape[0])
    return float(np.mean((p - y) ** 2))


def brier_decomposition(y_true, y_prob, n_bins: int = 15) -> dict:
    """Murphy (1973) decomposition: Brier = reliability - resolution + uncertainty.

    Reliability (calibration loss) is zero for a perfectly calibrated
    predictor; resolution (sharpness reward) is large when bin accuracies
    spread away from the base rate; uncertainty is the irreducible
    ``base_rate * (1 - base_rate)`` term; ``within_bin`` is the binned
    sharpness residual ``mean((p - conf_bin)^2)``; ``brier_binned`` is the
    Brier score of the binned (piecewise-constant) forecast. The exact
    Murphy identity is ``brier_binned = reliability - resolution +
    uncertainty``; the ``check`` field carries that reconstruction residual,
    which must be ~0 for a correct implementation. (The raw-probability
    Brier additionally differs by the within-bin covariance term, so it is
    reported separately rather than folded into ``check``.)
    """
    y = _as_binary_labels(y_true)
    p = _as_probs(y_prob, y.shape[0])
    base = float(y.mean())
    tab = calibration_table(y, p, n_bins=n_bins, strategy="equal-width")
    n_bins = tab["n_bins"]
    w = tab["counts"] / tab["n"]
    reliability = float(np.sum(w * (tab["confidence"] - tab["accuracy"]) ** 2))
    resolution = float(np.sum(w * (tab["accuracy"] - base) ** 2))
    uncertainty = float(base * (1.0 - base))
    brier = brier_score(y, p)
    # Full-length bin mapping: calibration_table drops empty bins, so rebuild
    # the per-sample bin confidences on the complete equal-width grid.
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    bin_conf = np.zeros(n_bins)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            bin_conf[b] = p[m].mean()
    within_bin = float(np.mean((p - bin_conf[idx]) ** 2))
    brier_binned = float(np.mean((bin_conf[idx] - y) ** 2))
    recon = reliability - resolution + uncertainty
    return {
        "brier": brier,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "within_bin": within_bin,
        "brier_binned": brier_binned,
        "check": brier_binned - recon,  # ~0: exact Murphy partition of binned preds
    }


def threshold_at_fpr(y_true, scores, target_fpr: float) -> float:
    """Most permissive score threshold with empirical FPR <= ``target_fpr``.

    Predict positive iff ``score >= tau``. Scans candidate thresholds from
    low to high and returns the first with ``mean(neg >= tau) <= target``.
    If no candidate qualifies (heavy ties at the top score), returns just
    above the maximum score, i.e. the predict-none operating point with
    FPR = 0 and TPR = 0. The fallback uses native float16/32 spacing for
    those input dtypes, or normalized float64 spacing otherwise. Above the
    chosen dtype's largest finite value, it is positive infinity.
    """
    y = _as_binary_labels(y_true)
    input_scores = np.asarray(scores)
    s = np.asarray(input_scores, dtype=float)
    if s.ndim != 1 or s.shape[0] != y.shape[0]:
        raise ValueError("scores must be 1-D with the same length as y_true")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be in [0, 1]")
    neg = s[y == 0]
    if neg.size == 0:
        raise ValueError("threshold_at_fpr needs at least one negative sample")
    # Count negatives at or above each candidate in sorted order instead of
    # rescanning every negative for every distinct score (quadratic work).
    candidates = np.unique(s)
    sorted_neg = np.sort(neg)
    n_at_or_above = neg.size - np.searchsorted(sorted_neg, candidates, side="left")
    for tau, count in zip(candidates, n_at_or_above):
        # Keep the Python-float comparison used by the original scan; NumPy
        # scalar targets can otherwise change promotion on NumPy 2.x.
        if float(count / neg.size) <= target_fpr:
            return float(tau)
    # A fixed epsilon can round back to the maximum for large scores.
    # Preserve low-precision input spacing: a float64 successor can round
    # back to the maximum when callers compare a float16/32 array to tau.
    if input_scores.dtype.kind == "f" and input_scores.dtype.itemsize < s.dtype.itemsize:
        with np.errstate(over="ignore", under="ignore"):
            return float(np.nextafter(input_scores.max(), input_scores.dtype.type(np.inf)))
    return math.nextafter(float(s.max()), math.inf)


def selective_risk_coverage(
    y_true, y_prob, target_fpr: float = 0.01, coverage: float | None = None
) -> dict:
    """Selective risk and coverage at a fixed-FPR operating point.

    The detection threshold ``tau`` comes from :func:`threshold_at_fpr` on
    the full sample. With ``coverage=None`` nothing abstains (coverage 1.0)
    and risk is the overall error rate. With ``coverage=c`` the head abstains
    on the ``1 - c`` fraction with the lowest confidence
    ``max(p, 1 - p)`` (deterministic index tie-break) and risk, FPR and TPR
    are computed on the retained fraction only. ``fpr``/``tpr`` are NaN when
    the retained fraction contains no negatives/positives.
    """
    y = _as_binary_labels(y_true)
    p = _as_probs(y_prob, y.shape[0])
    tau = threshold_at_fpr(y, p, target_fpr)
    n = y.shape[0]
    if coverage is None:
        mask = np.ones(n, dtype=bool)
        cov = 1.0
    else:
        if not 0.0 < coverage <= 1.0:
            raise ValueError("coverage must be in (0, 1]")
        conf = np.maximum(p, 1.0 - p)
        # NumPy 2.x keeps low-precision scalar arithmetic narrow, which can
        # round the sample count or overflow before retention is computed.
        if isinstance(coverage, (np.float16, np.float32)):
            coverage = float(coverage)
        k = max(1, int(round(coverage * n)))
        keep = np.argsort(-conf, kind="stable")[:k]
        mask = np.zeros(n, dtype=bool)
        mask[keep] = True
        cov = float(mask.mean())
    yr, pr = y[mask], p[mask]
    pred = (pr >= tau).astype(int)
    risk = float(np.mean(pred != yr))
    fpr = float(np.mean(pred[yr == 0] == 1)) if (yr == 0).any() else float("nan")
    tpr = float(np.mean(pred[yr == 1] == 1)) if (yr == 1).any() else float("nan")
    return {
        "tau": tau,
        "target_fpr": float(target_fpr),
        "coverage": cov,
        "risk": risk,
        "fpr": fpr,
        "tpr": tpr,
        "n_retained": int(mask.sum()),
        "n_total": int(n),
    }


def coverage_accuracy_curve(y_true, y_prob, target_fpr: float = 0.01, coverages=None) -> list[dict]:
    """Risk at each requested coverage level (risk-coverage curve points)."""
    if coverages is None:
        coverages = [1.0, 0.9, 0.8, 0.5, 0.2]
    return [selective_risk_coverage(y_true, y_prob, target_fpr=t, coverage=c) for c in coverages for t in [target_fpr]]


def average_precision(y_true, scores) -> float:
    """Area under the precision-recall curve via average-precision summation.

    Sum precision at each distinct descending score threshold, weighted by
    the increase in recall (Davis & Goadrich, 2006). Equal scores enter
    together, so row order within a tie does not affect the result. Returns
    NaN when there are no positives; 1.0 for a perfect ranking. Scores must
    be finite; they need not be probabilities.
    """
    y = _as_binary_labels(y_true)
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.shape[0] != y.shape[0]:
        raise ValueError("scores must be 1-D with the same length as y_true")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    ranked = y[order]
    tp = np.cumsum(ranked)
    s_sorted = s[order]
    group_end = np.flatnonzero(np.concatenate([s_sorted[:-1] != s_sorted[1:], [True]]))
    group_tp = tp[group_end]
    positives_added = np.diff(np.concatenate([[0], group_tp]))
    precision = group_tp / (group_end + 1)
    return float(np.sum(positives_added * precision) / n_pos)


def auroc(y_true, scores) -> float:
    """Area under the ROC curve (grouped-trapezoid; ties handled correctly).

    Scores must be finite; they need not be probabilities.
    """
    y = _as_binary_labels(y_true)
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.shape[0] != y.shape[0]:
        raise ValueError("scores must be 1-D with the same length as y_true")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    ranked = y[order]
    tp = np.concatenate([[0], np.cumsum(ranked == 1)]) / n_pos
    fp = np.concatenate([[0], np.cumsum(ranked == 0)]) / n_neg
    # Group tied scores: evaluate the curve only at score changes.
    s_sorted = s[order]
    change = np.concatenate([s_sorted[:-1] != s_sorted[1:], [True]])
    # Keep the predict-none origin before the first complete score group.
    grouped_tp = np.concatenate([[0.0], tp[1:][change]])
    grouped_fp = np.concatenate([[0.0], fp[1:][change]])
    # NumPy 1.24 is supported; trapezoid was introduced in NumPy 2.0.
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    return float(integrate(grouped_tp, grouped_fp))
