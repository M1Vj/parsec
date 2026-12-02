"""Deterministic reporting plane for PARSEC.

Turns a directory of per-example prediction files into the study's tables,
figures and narrative inputs -- entirely locally, with ``numpy`` + stdlib
only (``matplotlib`` is used only if already installed, otherwise a
dependency-free built-in PNG renderer draws the figures).

Prediction file format (``.npz``, one file per matrix cell)
-----------------------------------------------------------
Filename: ``<rung>__<regime>__<attack>__seed<seed>.npz`` where ``rung``,
``regime`` and ``attack`` must not themselves contain ``__``. Example::

    rung0__frozen__none__seed7.npz

Arrays inside:

* ``y_true`` -- (n,) binary 0/1 labels, required, non-empty.
* ``y_prob`` -- (n,) P(y=1) in [0, 1], required unless ``logits`` are given.
* ``logits`` (optional) -- (n,) binary logits or (n, 2) two-class logits from
  the *evaluation* split, plus a scalar ``temperature``. The temperature must
  have been fitted on a held-out calibration split upstream; this module only
  ever *applies* it (``calibration.calibrated_proba``) and records it. Fitting
  a temperature here is forbidden -- ``fit_temperature`` must never be called
  from reporting code, and the test suite greps for it.
* ``rung`` / ``regime`` / ``attack`` / ``seed`` (optional metadata): when all
  four are present they define the cell key; when partially present the file
  is rejected; when absent the key comes from the filename.

Cell key and ordering
---------------------
One row per ``(rung, regime, attack, seed)``. Rows are always sorted by that
fixed key (seed numerically). The expected matrix is the Cartesian product of
the observed rung/regime/attack/seed values; combinations with no prediction
file render as ``not_run`` -- never as invented numbers, never silently
dropped. A seed present for one attack but absent for another therefore
produces explicit ``not_run`` cells plus a ``missing_cells`` list in
``summary.json``.

Estimators (exactly the pre-registered ones)
--------------------------------------------
* Debiased ECE, B=15 equal-width bins: ``metrics.expected_calibration_error``
  (``debias=True``).
* Brier score + Murphy decomposition: ``metrics.brier_score`` /
  ``metrics.brier_decomposition``.
* Selective risk / coverage at caller-chosen FPR, primary 0.01, secondary
  0.05: ``metrics.selective_risk_coverage``; risk-coverage curve at
  coverages 0.5..1.0 step 0.1 at the primary FPR.
* Split-conformal abstention (alpha=0.1): each cell is split 50/50 by a
  seeded shuffle (seed 11); the threshold comes from the calibration half
  with the finite-sample correction and abstention/coverage/set-size are
  measured on the test half. Abstain iff ``|C(x)| != 1``.
* Percentile bootstrap 95% CIs (2000 resamples, seed 0) on every reported
  number; the table carries intervals on the two headline columns
  (debiased ECE and selective risk at 1% FPR), ``summary.json`` on all.

Only ``numpy`` is required.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
import subprocess
import sys
import unicodedata
import zlib
from pathlib import Path

import numpy as np

from parsec import bootstrap as _bootstrap
from parsec import calibration as _calibration
from parsec import conformal as _conformal
from parsec import metrics as _metrics

try:
    from parsec import __version__ as _PACKAGE_VERSION
except Exception:  # pragma: no cover - import-time fallback
    _PACKAGE_VERSION = "unknown"

REPORT_CONTRACT = "parsec-report-v1"

# Pre-registered constants (PREREGISTRATION.md section 2-3). Overrides are
# accepted by render() for sensitivity checks but the values actually used
# are always recorded in summary.json.
N_BINS = 15
BIN_STRATEGY = "equal-width"
FPR_PRIMARY = 0.01
FPR_SECONDARY = 0.05
CONFORMAL_ALPHA = 0.1
CONFORMAL_SPLIT_SEED = 11
CONFORMAL_MIN_N = 4
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_ALPHA = 0.05
BOOTSTRAP_SEED = 0
RISK_COVERAGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
RISK_COV08 = 0.8
NOT_RUN = "not_run"

FILENAME_RE = re.compile(
    r"^(?P<rung>.+)__(?P<regime>.+)__(?P<attack>.+)__seed(?P<seed>\d+)\.npz$"
)


class ReportError(Exception):
    """User-facing reporting failure.

    The message always names the offending file and/or cell key so the
    failure is actionable. The CLI converts these to stderr + exit 2
    without a traceback.
    """


# ---------------------------------------------------------------------------
# Cell keys
# ---------------------------------------------------------------------------

def parse_key_from_filename(path: str | Path) -> tuple[str, str, str, int]:
    """Cell key from a ``<rung>__<regime>__<attack>__seed<N>.npz`` filename."""
    path = Path(path)
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ReportError(
            f"prediction filename {path.name!r} (in {path.parent}) does not match "
            f"'<rung>__<regime>__<attack>__seed<seed>.npz' "
            f"(rung/regime/attack must not contain '__')"
        )
    return (m.group("rung"), m.group("regime"), m.group("attack"), int(m.group("seed")))


def key_str(key: tuple[str, str, str, int]) -> str:
    """Stable string form used in summary.json and messages."""
    rung, regime, attack, seed = key
    return f"{rung}/{regime}/{attack}/seed{seed}"


# ---------------------------------------------------------------------------
# Prediction loading and validation
# ---------------------------------------------------------------------------

def _meta_value(z: np.lib.npyio.NpzFile, name: str):
    v = np.asarray(z[name]).tolist()
    if isinstance(v, bytes):
        v = v.decode("utf-8")
    return v


def _parse_metadata_key(z: np.lib.npyio.NpzFile, path: Path):
    names = set(z.files)
    meta_names = {"rung", "regime", "attack", "seed"}
    present = meta_names & names
    if not present:
        return None
    if present != meta_names:
        missing = sorted(meta_names - present)
        raise ReportError(
            f"{path.name}: incomplete embedded cell metadata "
            f"(present {sorted(present)}, missing {missing}); "
            f"either embed all of rung/regime/attack/seed or none (key from filename)"
        )
    try:
        rung, regime, attack = (
            str(_meta_value(z, "rung")),
            str(_meta_value(z, "regime")),
            str(_meta_value(z, "attack")),
        )
        seed = int(_meta_value(z, "seed"))
    except (ValueError, TypeError) as exc:
        raise ReportError(f"{path.name}: unparseable embedded cell metadata: {exc}") from None
    if not rung or not regime or not attack or seed < 0:
        raise ReportError(
            f"{path.name}: invalid embedded cell metadata "
            f"(rung={rung!r}, regime={regime!r}, attack={attack!r}, seed={seed!r})"
        )
    if "__" in rung or "__" in regime or "__" in attack:
        raise ReportError(
            f"{path.name}: embedded rung/regime/attack must not contain '__'"
        )
    return (rung, regime, attack, seed)


def load_cell(path: Path) -> dict:
    """Load and strictly validate one prediction file.

    Returns ``{"key", "y_true", "y_prob", "temperature", "calibrated"}``.
    Anything malformed raises :class:`ReportError` naming the file (and the
    key once known). Nothing is silently dropped or clipped beyond the
    estimator's own 1e-9 edge tolerance.
    """
    path = Path(path)
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise ReportError(f"{path.name}: cannot read .npz ({exc})") from None
    if not isinstance(z, np.lib.npyio.NpzFile):
        raise ReportError(
            f"{path.name}: expected a .npz archive with named arrays, "
            f"not standalone .npy array content"
        )
    with z:
        key = _parse_metadata_key(z, path)
        if key is None:
            key = parse_key_from_filename(path)
        kstr = key_str(key)

        names = set(z.files)
        if "y_true" not in names:
            raise ReportError(f"{path.name} [{kstr}]: missing required array 'y_true'")

        y_true = np.asarray(z["y_true"])
        if y_true.ndim != 1 or y_true.size == 0:
            raise ReportError(
                f"{path.name} [{kstr}]: y_true must be a non-empty 1-D array, "
                f"got shape {y_true.shape}"
            )
        flat = y_true.ravel().tolist()
        bad = next(
            (v for v in flat if v not in (0, 1, 0.0, 1.0, True, False)
             or (isinstance(v, float) and np.isnan(v))),
            None,
        )
        # NaN never equals itself, so check explicitly as well.
        if bad is None and any(isinstance(v, float) and np.isnan(v) for v in flat):
            bad = float("nan")
        if bad is None:
            try:
                vals = set(float(v) for v in flat)
            except (TypeError, ValueError):
                vals = set()
            if not vals.issubset({0.0, 1.0}):
                bad = sorted(vals - {0.0, 1.0}, key=repr)[:3]
        if bad is not None:
            raise ReportError(
                f"{path.name} [{kstr}]: y_true must be binary 0/1 "
                f"(found {bad!r}; no labels inferred or dropped)"
            )
        y = np.asarray([int(v) for v in flat], dtype=int)

        temperature = None
        calibrated = False
        if "logits" in names:
            if "temperature" not in names:
                raise ReportError(
                    f"{path.name} [{kstr}]: 'logits' present without 'temperature'; "
                    f"temperature must be fitted on a held-out split upstream and "
                    f"stored alongside the logits (reporting never fits it)"
                )
            try:
                temperature = float(np.asarray(z["temperature"]).tolist())
            except (ValueError, TypeError):
                raise ReportError(
                    f"{path.name} [{kstr}]: 'temperature' must be a scalar"
                ) from None
            if not np.isfinite(temperature) or temperature <= 0:
                raise ReportError(
                    f"{path.name} [{kstr}]: temperature must be positive finite, "
                    f"got {temperature!r}"
                )
            logits = np.asarray(z["logits"], dtype=float)
            if logits.ndim == 1:
                if logits.shape[0] != y.shape[0]:
                    raise ReportError(
                        f"{path.name} [{kstr}]: logits length {logits.shape[0]} "
                        f"mismatches y_true length {y.shape[0]}"
                    )
                p = np.asarray(_calibration.calibrated_proba(logits, temperature), dtype=float)
            elif logits.ndim == 2 and logits.shape[1] == 2:
                if logits.shape[0] != y.shape[0]:
                    raise ReportError(
                        f"{path.name} [{kstr}]: logits rows {logits.shape[0]} "
                        f"mismatch y_true length {y.shape[0]}"
                    )
                p = np.asarray(
                    _calibration.calibrated_proba(logits, temperature)[:, 1], dtype=float
                )
            else:
                raise ReportError(
                    f"{path.name} [{kstr}]: logits must be (n,) or (n, 2), "
                    f"got shape {logits.shape}"
                )
            calibrated = True
            if "y_prob" in names:
                claimed = np.asarray(z["y_prob"], dtype=float)
                if claimed.shape != p.shape or not np.allclose(claimed, p, atol=1e-6):
                    raise ReportError(
                        f"{path.name} [{kstr}]: embedded y_prob disagrees with "
                        f"calibrated_proba(logits, T={temperature!r}) beyond 1e-6; "
                        f"fix the file, reporting will not guess which is right"
                    )
        elif "y_prob" in names:
            p = np.asarray(z["y_prob"], dtype=float)
        else:
            raise ReportError(
                f"{path.name} [{kstr}]: need 'y_prob' (or 'logits'+'temperature')"
            )

        if p.ndim != 1 or p.shape[0] != y.shape[0]:
            raise ReportError(
                f"{path.name} [{kstr}]: y_prob must be 1-D with length {y.shape[0]}, "
                f"got shape {p.shape}"
            )
        bad_idx = next(
            (i for i, v in enumerate(p.tolist()) if not np.isfinite(v)), None
        )
        if bad_idx is not None:
            raise ReportError(
                f"{path.name} [{kstr}]: y_prob[{bad_idx}] is "
                f"{p.tolist()[bad_idx]!r} (NaN/inf forbidden; no imputation performed)"
            )
        bad_idx = next(
            (i for i, v in enumerate(p.tolist()) if v < -1e-9 or v > 1 + 1e-9), None
        )
        if bad_idx is not None:
            raise ReportError(
                f"{path.name} [{kstr}]: y_prob[{bad_idx}]={p.tolist()[bad_idx]!r} "
                f"outside [0, 1] (beyond 1e-9 edge tolerance)"
            )
    return {
        "key": key,
        "path": path,
        "y_true": y,
        "y_prob": np.clip(p, 0.0, 1.0),
        "temperature": temperature,
        "calibrated": calibrated,
    }


def collect_cells(predictions_dir: Path) -> dict[tuple, dict]:
    """Load every ``*.npz`` in a directory, keyed by cell key.

    Raises :class:`ReportError` for an empty directory or duplicate keys,
    naming the files involved.
    """
    files = sorted(predictions_dir.glob("*.npz"))
    if not files:
        raise ReportError(
            f"no prediction files (*.npz) in {predictions_dir} -- nothing to render; "
            f"every cell would be {NOT_RUN}"
        )
    cells: dict[tuple, dict] = {}
    first_path: dict[tuple, Path] = {}
    for path in files:
        cell = load_cell(path)
        key = cell["key"]
        if key in cells:
            raise ReportError(
                f"duplicate cell key {key_str(key)} from {first_path[key].name} "
                f"and {path.name}; one (rung, regime, attack, seed) must map to "
                f"exactly one file (no merging performed)"
            )
        cells[key] = cell
        first_path[key] = path
    return cells


def _expected_cell_keys(cells: dict[tuple, dict]) -> list[tuple]:
    """Return the inferred matrix after rejecting ambiguous serialized keys."""
    rungs = sorted({k[0] for k in cells})
    regimes = sorted({k[1] for k in cells})
    attacks = sorted({k[2] for k in cells})
    seeds = sorted({k[3] for k in cells})
    sorted_keys = [(ru, re_, at, se) for ru in rungs for re_ in regimes
                   for at in attacks for se in seeds]
    # The JSON keys and provenance labels must identify one tuple each,
    # including absent cells in the inferred Cartesian matrix.
    serialized_keys: dict[str, tuple] = {}
    for key in sorted_keys:
        label = key_str(key)
        previous = serialized_keys.get(label)
        if previous is not None:
            first = cells[previous]["path"].name if previous in cells else "missing cell"
            second = cells[key]["path"].name if key in cells else "missing cell"
            raise ReportError(
                f"ambiguous report cell key {label!r}: {previous!r} ({first}) "
                f"and {key!r} ({second}); rename rung/regime/attack metadata "
                f"so every expected cell has a unique serialized key"
            )
        serialized_keys[label] = key

    return sorted_keys


def validate_predictions(predictions_dir: str | Path) -> dict:
    """Validate prediction inputs and return a deterministic, JSON-safe inventory.

    Uses the same archive and inferred-matrix checks as :func:`render`, but
    computes no metrics or confidence intervals and writes no output files.
    Supplied temperatures are applied to logits by the existing loader; their
    fitting provenance and calibration quality are not verified. Missing cells
    refer only to combinations of observed metadata values. ``total_rows`` is
    the sum across files, not a count of distinct examples.
    """
    predictions_dir = Path(predictions_dir)
    if not predictions_dir.is_dir():
        raise ReportError(f"predictions dir not found: {predictions_dir}")
    cells = collect_cells(predictions_dir)
    expected = _expected_cell_keys(cells)
    inventory = []
    for key in sorted(cells):
        cell = cells[key]
        n = int(cell["y_true"].size)
        n_pos = int(np.count_nonzero(cell["y_true"]))
        inventory.append({
            "file": cell["path"].name, "key": key_str(key),
            "n": n, "n_pos": n_pos, "n_neg": n - n_pos,
            "calibrated": cell["calibrated"], "temperature": cell["temperature"],
        })
    return {
        "contract": "parsec-validation-v1",
        "status": "valid",
        "validated_files": len(inventory),
        "total_rows": sum(cell["n"] for cell in inventory),
        "cells": inventory,
        "missing_cells": [key_str(key) for key in expected if key not in cells],
    }


# ---------------------------------------------------------------------------
# Metrics per cell
# ---------------------------------------------------------------------------

def _safe_bootstrap(y: np.ndarray, p: np.ndarray, metric: str,
                    target_fpr: float, n_resamples: int,
                    alpha: float, seed: int) -> dict:
    try:
        out = _bootstrap.bootstrap_ci_metric(
            y, p, metric,
            n_resamples=n_resamples, alpha=alpha, seed=seed,
            target_fpr=target_fpr, n_bins=N_BINS,
        )
        out["status"] = "ok"
        return out
    except ValueError as exc:
        return {
            "metric": metric, "target_fpr": float(target_fpr),
            "point": float("nan"), "lo": float("nan"), "hi": float("nan"),
            "n_resamples": int(n_resamples), "n_usable": 0,
            "alpha": float(alpha), "seed": int(seed),
            "status": f"failed: {exc}",
        }


def conformal_stats(y: np.ndarray, p: np.ndarray,
                    alpha: float, split_seed: int) -> dict:
    """Within-cell split-conformal abstention (documented demonstration).

    The cell sample is split 50/50 by a seeded shuffle (seed 11 per the
    pre-registered conformal seed): threshold from the calibration half with
    the finite-sample correction, abstention/coverage/set-size measured on
    the test half. Abstain iff ``|C(x)| != 1``. Exchangeability holds
    by construction only within the cell's attack condition.

    An unbounded threshold is encoded as ``tau=None, tau_unbounded=True``
    rather than a non-standard JSON Infinity token. Finite and skipped
    results retain their existing representation.
    """
    n = int(y.shape[0])
    if n < CONFORMAL_MIN_N:
        nan = float("nan")
        return {"tau": nan, "coverage": nan, "mean_set_size": nan,
                "abstention_rate": nan, "n_cal": 0, "n_test": n,
                "status": f"n={n} < {CONFORMAL_MIN_N}, skipped"}
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n)
    n_cal = n // 2
    cal_idx, test_idx = perm[:n_cal], perm[n_cal:]
    probs = np.column_stack([1.0 - p, p])
    scores = _conformal.nonconformity_scores(probs[cal_idx], y[cal_idx])
    tau = _conformal.split_conformal_threshold(scores, alpha=alpha)
    sets = _conformal.prediction_sets(probs[test_idx], tau)
    abst = _conformal.abstain_from_sets(sets)
    return {
        "tau": None if np.isposinf(tau) else float(tau),
        **({"tau_unbounded": True} if np.isposinf(tau) else {}),
        "coverage": float(_conformal.marginal_coverage(sets, y[test_idx])),
        "mean_set_size": float(_conformal.mean_set_size(sets)),
        "abstention_rate": float(np.asarray(abst).mean()),
        "n_cal": int(n_cal),
        "n_test": int(n - n_cal),
        "status": "ok",
    }


def compute_cell_metrics(y: np.ndarray, p: np.ndarray,
                         n_resamples: int = BOOTSTRAP_RESAMPLES,
                         alpha: float = BOOTSTRAP_ALPHA,
                         seed: int = BOOTSTRAP_SEED,
                         conformal_alpha: float = CONFORMAL_ALPHA,
                         conformal_seed: int = CONFORMAL_SPLIT_SEED) -> dict:
    """Every pre-registered number for one cell.

    Degenerate predictions (single-class samples) yield ``NaN`` metrics with
    ``status`` notes -- explicit ``n/a`` cells, never fabricated values.
    """
    n = int(y.shape[0])
    tab = _metrics.calibration_table(y, p, n_bins=N_BINS, strategy=BIN_STRATEGY)
    assert int(tab["counts"].sum()) == n, "bin counts must partition the sample"
    bdec = _metrics.brier_decomposition(y, p, n_bins=N_BINS)

    try:
        op01 = _metrics.selective_risk_coverage(y, p, target_fpr=FPR_PRIMARY)
        op01["status"] = "ok"
    except ValueError as exc:
        op01 = {"status": f"failed: {exc}", "tau": float("nan"),
                "target_fpr": FPR_PRIMARY, "coverage": float("nan"),
                "risk": float("nan"), "fpr": float("nan"), "tpr": float("nan"),
                "n_retained": 0, "n_total": n}
    try:
        op05 = _metrics.selective_risk_coverage(y, p, target_fpr=FPR_SECONDARY)
        op05["status"] = "ok"
    except ValueError as exc:
        op05 = {"status": f"failed: {exc}", "tau": float("nan"),
                "target_fpr": FPR_SECONDARY, "coverage": float("nan"),
                "risk": float("nan"), "fpr": float("nan"), "tpr": float("nan"),
                "n_retained": 0, "n_total": n}
    try:
        curve = _metrics.coverage_accuracy_curve(
            y, p, target_fpr=FPR_PRIMARY, coverages=list(RISK_COVERAGES))
        curve_status = "ok"
    except ValueError as exc:
        curve = None
        curve_status = f"failed: {exc}"

    idx08 = list(RISK_COVERAGES).index(RISK_COV08)
    risk_cov08 = float(curve[idx08]["risk"]) if curve is not None else float("nan")

    conf = conformal_stats(y, p, conformal_alpha, conformal_seed)
    ci_ece = _safe_bootstrap(y, p, "ece", FPR_PRIMARY, n_resamples, alpha, seed)
    ci_brier = _safe_bootstrap(y, p, "brier", FPR_PRIMARY, n_resamples, alpha, seed)
    ci_auprc = _safe_bootstrap(y, p, "auprc", FPR_PRIMARY, n_resamples, alpha, seed)
    ci_auroc = _safe_bootstrap(y, p, "auroc", FPR_PRIMARY, n_resamples, alpha, seed)
    ci_risk = _safe_bootstrap(y, p, "risk_at_fpr", FPR_PRIMARY, n_resamples, alpha, seed)
    ci_tpr = _safe_bootstrap(y, p, "tpr_at_fpr", FPR_PRIMARY, n_resamples, alpha, seed)

    return {
        "n": n,
        "n_pos": int(y.sum()),
        "base_rate": float(y.mean()),
        "auroc": float(_metrics.auroc(y, p)),
        "auprc": float(_metrics.average_precision(y, p)),
        "ece": float(_metrics.expected_calibration_error(
            y, p, n_bins=N_BINS, strategy=BIN_STRATEGY, debias=True)),
        "brier": bdec,
        "calibration_table": {
            "counts": [int(c) for c in tab["counts"]],
            "accuracy": [float(a) for a in tab["accuracy"]],
            "confidence": [float(c) for c in tab["confidence"]],
            "bin_lo": [float(v) for v in tab["bin_lo"]],
            "bin_hi": [float(v) for v in tab["bin_hi"]],
        },
        "op_primary": op01,
        "op_secondary": op05,
        "risk_coverage_curve": curve,
        "risk_coverage_status": curve_status,
        "risk_at_cov08": risk_cov08,
        "conformal": conf,
        "ci": {"ece": ci_ece, "brier": ci_brier, "auprc": ci_auprc,
               "auroc": ci_auroc, "risk_at_fpr": ci_risk, "tpr_at_fpr": ci_tpr},
    }


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def fmt(x: float) -> str:
    """Point estimate: 4 decimals, NaN renders as n/a (never blank)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(v):
        return "n/a"
    return f"{v:.4f}"


def fmt_ci(point: float, lo: float, hi: float) -> str:
    """Headline cell: point estimate with 95% interval, or n/a."""
    vals = [float(point), float(lo), float(hi)]
    if not all(np.isfinite(v) for v in vals):
        return "n/a"
    return f"{vals[0]:.4f} [{vals[1]:.4f}, {vals[2]:.4f}]"


# ---------------------------------------------------------------------------
# Table 1
# ---------------------------------------------------------------------------

TABLE_COLUMNS = ["rung", "regime", "attack", "seed", "n", "AUROC", "AUPRC",
                 "ECE_db [95% CI]", "Brier", "risk@1%FPR [95% CI]", "TPR@1%",
                 "risk@5%FPR", "risk@cov0.8", "abst_rate"]


def _cell_row(key, m: dict) -> list[str]:
    rung, regime, attack, seed = key
    ci_ece, ci_risk = m["ci"]["ece"], m["ci"]["risk_at_fpr"]
    return [rung, regime, attack, f"seed{seed}", str(m["n"]),
            fmt(m["auroc"]), fmt(m["auprc"]),
            fmt_ci(ci_ece["point"], ci_ece["lo"], ci_ece["hi"]),
            fmt(m["brier"]["brier"]),
            fmt_ci(ci_risk["point"], ci_risk["lo"], ci_risk["hi"]),
            fmt(m["op_primary"]["tpr"]), fmt(m["op_secondary"]["risk"]),
            fmt(m["risk_at_cov08"]), fmt(m["conformal"]["abstention_rate"])]


def _mean_row(group_key, present: list[dict]) -> list[str]:
    def mean_of(fn):
        vals = [fn(m) for m in present]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    rung, regime, attack = group_key
    n_sum = sum(m["n"] for m in present)
    return [rung, regime, attack, f"mean(k={len(present)})", str(n_sum),
            fmt(mean_of(lambda m: m["auroc"])),
            fmt(mean_of(lambda m: m["auprc"])),
            fmt(mean_of(lambda m: m["ece"])),
            fmt(mean_of(lambda m: m["brier"]["brier"])),
            fmt(mean_of(lambda m: m["op_primary"]["risk"])),
            fmt(mean_of(lambda m: m["op_primary"]["tpr"])),
            fmt(mean_of(lambda m: m["op_secondary"]["risk"])),
            fmt(mean_of(lambda m: m["risk_at_cov08"])),
            fmt(mean_of(lambda m: m["conformal"]["abstention_rate"]))]


def render_table1(sorted_keys: list[tuple], metrics_by_key: dict[tuple, dict],
                  params: dict) -> str:
    """Markdown Table 1: one row per cell, not_run where predictions are absent."""
    rows: list[list[str]] = []
    groups: dict[tuple, list[tuple]] = {}
    for key in sorted_keys:
        groups.setdefault(key[:3], []).append(key)
        if key in metrics_by_key:
            rows.append(_cell_row(key, metrics_by_key[key]))
        else:
            rung, regime, attack, seed = key
            rows.append([rung, regime, attack, f"seed{seed}"] + [NOT_RUN] * 10)
    for group_key in sorted(groups):
        present = [metrics_by_key[k] for k in groups[group_key] if k in metrics_by_key]
        if len(present) >= 1 and len(groups[group_key]) > 1:
            rows.append(_mean_row(group_key, present))

    widths = [len(c) for c in TABLE_COLUMNS]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = []
    lines.append("| " + " | ".join(
        c.ljust(widths[i]) for i, c in enumerate(TABLE_COLUMNS)) + " |")
    lines.append("| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |")
    for row in rows:
        lines.append("| " + " | ".join(
            cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |")

    notes = [
        "",
        f"Params: debiased ECE, B={params['n_bins']} equal-width; "
        f"FPR points {params['fpr_primary']}/{params['fpr_secondary']}; "
        f"conformal alpha={params['conformal_alpha']} (within-cell 50/50 split, "
        f"seed {params['conformal_seed']}); bootstrap {params['bootstrap_resamples']} "
        f"resamples, alpha={params['bootstrap_alpha']}, seed {params['bootstrap_seed']}.",
        f"`{NOT_RUN}` = no prediction file for that (rung, regime, attack, seed); "
        "no number is claimed for such cells. `n/a` = predictions exist but the "
        "metric is undefined there (e.g. single-class sample); see summary.json "
        "`status` fields. `mean(k=K)` rows average the available seeds only.",
        "Temperature, if any, was fitted on a held-out split upstream and only "
        "applied here; reporting never fits it.",
    ]
    return "# Table 1 -- PARSEC decision-head results at matched FPR\n\n" \
        + "\n".join(lines) + "\n" + "\n".join(notes) + "\n"


# ---------------------------------------------------------------------------
# Figures: matplotlib when available, otherwise dependency-free PNG
# ---------------------------------------------------------------------------

_PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
            (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127)]
_GRAY = (150, 150, 150)
_GRID = (210, 210, 210)
_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)

_FONT: dict[str, list[str]] = {
    "A": [" # ", "# #", "###", "# #", "# #"],
    "B": ["## ", "# #", "## ", "# #", "## "],
    "C": [" ##", "#  ", "#  ", "#  ", " ##"],
    "D": ["## ", "# #", "# #", "# #", "## "],
    "E": ["###", "#  ", "## ", "#  ", "###"],
    "F": ["###", "#  ", "## ", "#  ", "#  "],
    "G": [" ##", "#  ", "# #", "# #", " ##"],
    "H": ["# #", "# #", "###", "# #", "# #"],
    "I": ["###", " # ", " # ", " # ", "###"],
    "J": ["  #", "  #", "  #", "# #", "###"],
    "K": ["# #", "# #", "## ", "# #", "# #"],
    "L": ["#  ", "#  ", "#  ", "#  ", "###"],
    "M": ["# #", "###", "###", "# #", "# #"],
    "N": ["## ", "# #", "# #", "# #", "# #"],
    "O": [" # ", "# #", "# #", "# #", " # "],
    "P": ["## ", "# #", "## ", "#  ", "#  "],
    "Q": [" # ", "# #", "# #", "## ", " ##"],
    "R": ["## ", "# #", "## ", "# #", "# #"],
    "S": [" ##", "#  ", " # ", "  #", "## "],
    "T": ["###", " # ", " # ", " # ", " # "],
    "U": ["# #", "# #", "# #", "# #", "###"],
    "V": ["# #", "# #", "# #", "# #", " # "],
    "W": ["# #", "# #", "###", "###", "# #"],
    "X": ["# #", "# #", " # ", "# #", "# #"],
    "Y": ["# #", "# #", " # ", " # ", " # "],
    "Z": ["###", "  #", " # ", "#  ", "###"],
    "0": ["###", "# #", "# #", "# #", "###"],
    "1": [" # ", "## ", " # ", " # ", "###"],
    "2": ["###", "  #", "###", "#  ", "###"],
    "3": ["###", "  #", " ##", "  #", "###"],
    "4": ["# #", "# #", "###", "  #", "  #"],
    "5": ["###", "#  ", "###", "  #", "###"],
    "6": ["###", "#  ", "###", "# #", "###"],
    "7": ["###", "  #", "  #", " # ", " # "],
    "8": ["###", "# #", "###", "# #", "###"],
    "9": ["###", "# #", "###", "  #", "###"],
    " ": ["   ", "   ", "   ", "   ", "   "],
    ".": ["   ", "   ", "   ", "   ", " # "],
    "-": ["   ", "   ", "###", "   ", "   "],
    "+": ["   ", " # ", "###", " # ", "   "],
    "%": ["# #", "  #", " # ", "#  ", "# #"],
    "(": ["  #", " # ", " # ", " # ", "  #"],
    ")": ["#  ", " # ", " # ", " # ", "#  "],
    "[": ["###", "#  ", "#  ", "#  ", "###"],
    "]": ["###", "  #", "  #", "  #", "###"],
    ",": ["   ", "   ", "   ", " # ", "#  "],
    "/": ["  #", "  #", " # ", "#  ", "#  "],
    ":": ["   ", " # ", "   ", " # ", "   "],
    "=": ["   ", "###", "   ", "###", "   "],
    "_": ["   ", "   ", "   ", "   ", "###"],
    "?": ["###", "# #", "  #", "   ", "  # "],
}


def _sanitize_text(s: str) -> str:
    return "".join(c if c in _FONT else "?" for c in s.upper())


class _Canvas:
    """Minimal deterministic raster surface (RGB, top-down)."""

    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.buf = bytearray(_WHITE * (width * height))

    def px(self, x: int, y: int, color):
        if 0 <= x < self.w and 0 <= y < self.h:
            o = (y * self.w + x) * 3
            self.buf[o:o + 3] = bytes(color)

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color):
        for y in range(max(0, y0), min(self.h, y1)):
            for x in range(max(0, x0), min(self.w, x1)):
                self.px(x, y, color)

    def line(self, x0: int, y0: int, x1: int, y1: int, color, dashed=False):
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        steps = max(dx, dy)
        if steps == 0:
            self.px(x0, y0, color)
            return
        for i in range(steps + 1):
            if dashed and (i // 5) % 2 == 1:
                continue
            t = i / steps
            self.px(round(x0 + (x1 - x0) * t), round(y0 + (y1 - y0) * t), color)

    def square(self, xc: int, yc: int, r: int, color):
        self.fill_rect(xc - r, yc - r, xc + r + 1, yc + r + 1, color)

    def text(self, x: int, y: int, s: str, color=_BLACK):
        s = _sanitize_text(s)
        for i, ch in enumerate(s):
            glyph = _FONT[ch]
            ox = x + i * 4
            for r, row in enumerate(glyph):
                for c, bit in enumerate(row):
                    if bit == "#":
                        self.px(ox + c, y + r, color)

    def text_v(self, x: int, y_bottom: int, s: str, color=_BLACK):
        """Vertical label reading bottom-to-top."""
        s = _sanitize_text(s)
        for i, ch in enumerate(s):
            glyph = _FONT[ch]
            oy = y_bottom - (i + 1) * 6
            for r, row in enumerate(glyph):
                for c, bit in enumerate(row):
                    if bit == "#":
                        self.px(x + c, oy + r, color)


def _png_bytes(canvas: _Canvas) -> bytes:
    raw = b"".join(
        b"\x00" + bytes(canvas.buf[y * canvas.w * 3:(y + 1) * canvas.w * 3])
        for y in range(canvas.h)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        out = struct.pack(">I", len(data)) + tag + data
        return out + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", canvas.w, canvas.h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


_FIG_W, _FIG_H = 660, 500
_ML, _MR, _MT, _MB = 70, 170, 52, 56  # left/right/top/bottom margins


def _base_figure(title: str, xlabel: str, ylabel: str,
                 xlim, ylim, xticks, yticks,
                 series: list[dict], diagonal: bool = False,
                 gaps: list[tuple[float, float]] | None = None) -> bytes:
    """Deterministic multi-series plot. Series entries: xs, ys, color, label,
    marker ('square'|None). Optional ``gaps``: list of (x, accuracy) whose
    vertical gap to the diagonal is drawn as a gray calibration-error stem."""
    cv = _Canvas(_FIG_W, _FIG_H)
    pw, ph = _FIG_W - _ML - _MR, _FIG_H - _MT - _MB
    x0, x1 = xlim
    y0, y1 = ylim

    def mx(x):
        return _ML + round((x - x0) / (x1 - x0) * pw) if x1 > x0 else _ML

    def my(y):
        return _MT + ph - round((y - y0) / (y1 - y0) * ph) if y1 > y0 else _MT + ph

    max_title = (_FIG_W - 16) // 4
    cv.text(8, 8, title[:max_title])
    # Grid + border.
    for t in xticks:
        cv.line(mx(t), _MT, mx(t), _MT + ph, _GRID)
    for t in yticks:
        cv.line(_ML, my(t), _ML + pw, my(t), _GRID)
    cv.line(_ML, _MT, _ML + pw, _MT, _BLACK)
    cv.line(_ML, _MT + ph, _ML + pw, _MT + ph, _BLACK)
    cv.line(_ML, _MT, _ML, _MT + ph, _BLACK)
    cv.line(_ML + pw, _MT, _ML + pw, _MT + ph, _BLACK)
    for t in xticks:
        cv.line(mx(t), _MT + ph, mx(t), _MT + ph + 5, _BLACK)
        label = f"{t:.2f}"
        cv.text(mx(t) - len(label) * 2, _MT + ph + 8, label)
    for t in yticks:
        cv.line(_ML - 5, my(t), _ML, my(t), _BLACK)
        label = f"{t:.2f}"
        cv.text(_ML - 8 - len(label) * 4, my(t) - 2, label)
    cv.text(_ML + pw // 2 - len(xlabel) * 2, _FIG_H - 20, xlabel)
    cv.text_v(14, _MT + ph // 2 + len(ylabel) * 3, ylabel)

    if diagonal:
        cv.line(mx(x0), my(y0), mx(x1), my(y1), _GRAY, dashed=True)
    for gx, gy in gaps or []:
        cv.line(mx(gx), my(gx), mx(gx), my(gy), _GRAY)
    for s in series:
        xs, ys = s["xs"], s["ys"]
        color = s["color"]
        pts = [(mx(x), my(y)) for x, y in zip(xs, ys)]
        for i in range(1, len(pts)):
            cv.line(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1], color)
        if s.get("marker") == "square":
            for px_, py_ in pts:
                cv.square(px_, py_, 3, color)
    # Legend in the right margin.
    lx = _FIG_W - _MR + 12
    ly = _MT + 6
    for i, s in enumerate(series):
        yy = ly + i * 14
        cv.line(lx, yy + 2, lx + 20, yy + 2, s["color"])
        if s.get("marker") == "square":
            cv.square(lx + 10, yy + 2, 3, s["color"])
        cv.text(lx + 24, yy, s["label"][:22])
    return _png_bytes(cv)


def _reliability_png_stdlib(key, m: dict) -> bytes:
    cal = m["calibration_table"]
    xs = cal["confidence"]
    ys = cal["accuracy"]
    rung, regime, attack, seed = key
    title = (f"RELIABILITY: {rung} {regime} {attack} SEED{seed} "
             f"(N={m['n']} ECE={m['ece']:.4f})")
    series = [{"xs": xs, "ys": ys, "color": _PALETTE[0],
               "label": "BIN ACC", "marker": "square"}]
    gaps = list(zip(xs, ys))  # vertical stems: diagonal -> bin point.
    return _base_figure(title, "MEAN PREDICTED PROB", "EMPIRICAL ACC",
                        (0.0, 1.0), (0.0, 1.0),
                        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                        series, diagonal=True, gaps=gaps)


def _risk_curve_png_stdlib(group_label: str, curves: list[dict]) -> bytes:
    all_risk = [r for c in curves for r in c["ys"]]
    ymax = max(all_risk) if all_risk else 0.0
    ymax = max(ymax * 1.15, 0.01)
    yticks = [round(ymax * i / 4, 4) for i in range(5)]
    series = [{"xs": c["xs"], "ys": c["ys"], "color": _PALETTE[i % len(_PALETTE)],
               "label": c["label"], "marker": "square"}
              for i, c in enumerate(curves)]
    return _base_figure(
        f"SELECTIVE RISK VS COVERAGE @1% FPR: {group_label}",
        "COVERAGE", "RISK", (0.45, 1.02), (0.0, ymax),
        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], yticks, series)


def _reliability_png_mpl(key, m: dict) -> bytes:
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cal = m["calibration_table"]
    xs = np.asarray(cal["confidence"], dtype=float)
    ys = np.asarray(cal["accuracy"], dtype=float)
    rung, regime, attack, seed = key
    fig = plt.figure(figsize=(6.6, 5.0), dpi=100)
    ax = fig.add_subplot(1, 1, 1)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.vlines(xs, np.minimum(xs, ys), np.maximum(xs, ys), colors="gray", linewidth=1)
    ax.scatter(xs, ys, s=36, color="#1f77b4", zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("empirical accuracy")
    ax.set_title(f"reliability: {rung} {regime} {attack} seed{seed} "
                 f"(n={m['n']}, ECE={m['ece']:.4f})")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _risk_curve_png_mpl(group_label: str, curves: list[dict]) -> bytes:
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(6.6, 5.0), dpi=100)
    ax = fig.add_subplot(1, 1, 1)
    for c in curves:
        ax.plot(c["xs"], c["ys"], marker="s", label=c["label"])
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("coverage")
    ax.set_ylabel("selective risk @1% FPR")
    ax.set_title(f"selective risk vs coverage @1% FPR: {group_label}")
    ax.legend(loc="best", fontsize="small")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    """Return the checkout HEAD, not a clean-tree attestation."""
    try:
        module = Path(__file__).resolve()
        repo = module.parents[2]
        relative = "src/parsec/report.py"
        if module != repo / relative:
            return "unknown"

        # Metadata must describe this checkout, not a calling Git hook's repo.
        env = {key: value for key, value in os.environ.items()
               if not key.upper().startswith("GIT_")}

        def git(*args: str) -> subprocess.CompletedProcess[bytes]:
            return subprocess.run(["git", *args], cwd=repo, env=env,
                                  capture_output=True, timeout=10)

        root = git("rev-parse", "--show-toplevel")
        # Remove the output delimiter, not whitespace in a valid path.
        root_path = root.stdout.removesuffix(b"\n")
        if os.name == "nt":
            root_path = root_path.removesuffix(b"\r")
        if root.returncode != 0 or Path(os.fsdecode(root_path)).resolve() != repo:
            return "unknown"
        out = git("rev-parse", "HEAD")
        object_id = out.stdout.strip()
        if out.returncode != 0 or not re.fullmatch(rb"[0-9a-f]{40}|[0-9a-f]{64}",
                                                   object_id):
            return "unknown"
        sha = object_id.decode("ascii")
        tracked = git("cat-file", "-t", f"{sha}:{relative}")
        if tracked.returncode == 0 and tracked.stdout.strip() == b"blob":
            return sha
    except Exception:
        pass
    return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_render_destinations(outputs: tuple[Path, ...],
                                  inputs: tuple[Path, ...]) -> None:
    """Reject conflicting paths before rendering, not deliberate same-path reruns."""
    def identity(path: Path, *, output: bool = False) -> tuple[int, int] | None:
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        if output and stat.S_ISDIR(info.st_mode):
            raise ReportError(f"report output must not be a directory: {path}")
        return info.st_dev, info.st_ino

    def portable_key(path: Path) -> tuple[str, ...]:
        return tuple(unicodedata.normalize("NFC", part).casefold()
                     for part in path.parts)

    try:
        resolved_inputs = {p.resolve() for p in inputs}
        input_ids = {key for p in inputs if (key := identity(p)) is not None}
        # Treat case or canonical Unicode spelling variants conservatively so
        # not-yet-created names cannot collide on case-insensitive volumes.
        resolved_outputs: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
        output_ids: set[tuple[int, int]] = set()
        for out in outputs:
            resolved = out.resolve()
            portable = portable_key(resolved)
            # mkdir and write traverse the supplied parents, even when a ".."
            # later normalizes away a component that is a planned report file.
            parents = {portable_key(p) for p in resolved.parents}
            parents.update(portable_key(p.resolve()) for p in out.parents)
            original_key = identity(out, output=True)
            if original_key is None and out.is_symlink():
                raise ReportError(f"report output must not be a dangling symlink: {out}")
            # A missing component before ".." can hide an existing hard link
            # until directory creation makes the supplied spelling reachable.
            resolved_key = (original_key if out == resolved
                            else identity(resolved, output=True))
            keys = {key for key in (original_key, resolved_key) if key is not None}
            if resolved in resolved_inputs or keys & input_ids:
                raise ReportError(f"report output overlaps a prediction input: {out}")
            if (portable in parents or keys & output_ids
                    or any(portable == p or portable in prior_parents or p in parents
                           for p, prior_parents in resolved_outputs.items())):
                raise ReportError(f"report output paths overlap: {out}")
            if any(part == ".." and not Path(*out.parts[:i]).is_dir()
                   for i, part in enumerate(out.parts)):
                raise ReportError(f"report output traverses a missing or non-directory parent: {out}")
            for parent in out.parents:
                try:
                    info = parent.lstat()
                except FileNotFoundError:
                    continue  # ordinary missing dirs may be created
                if stat.S_ISLNK(info.st_mode):
                    try:
                        info = parent.stat()
                    except FileNotFoundError as exc:
                        raise ReportError(f"report output has a dangling directory link: {parent}") from exc
                if not stat.S_ISDIR(info.st_mode):
                    raise ReportError(f"report output parent is not a directory: {parent}")
            resolved_outputs[portable] = parents
            output_ids.update(keys)
    except (OSError, RuntimeError) as exc:
        raise ReportError(f"cannot resolve report paths: {exc}") from exc


def render(predictions_dir: str | Path, out_dir: str | Path, *,
           bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
           bootstrap_alpha: float = BOOTSTRAP_ALPHA,
           bootstrap_seed: int = BOOTSTRAP_SEED,
           conformal_alpha: float = CONFORMAL_ALPHA,
           conformal_seed: int = CONFORMAL_SPLIT_SEED,
           results_md: str | Path | None = None,
           fresh_output: bool = False) -> dict:
    """Render tables, figures and summary from a predictions directory.

    Writes ``table1.md``, ``summary.json`` and ``figures/*.png`` under
    ``out_dir`` (plus ``results_md`` when given). Pure function of the
    prediction files + params: no network, no wall-clock timestamps, no
    randomness beyond the fixed seeds. Returns the summary dict.
    Ambiguous serialized keys in the expected matrix are rejected before
    metrics are computed or outputs are written. Planned artifact names that
    differ only in case or canonical Unicode spelling are also rejected, for
    portability across filesystems. This is a preflight for stable paths,
    not a check for separate mount points that expose the same absent file.
    Dangling output symlinks and parent traversal through missing folders
    are refused rather than made reachable by creating directories.
    ``fresh_output`` requires a new output directory below an existing parent.
    Optional Markdown must be a direct child of that newly created directory.
    """
    predictions_dir = Path(predictions_dir)
    out_dir = Path(out_dir)
    markdown_path = Path(results_md) if results_md is not None else None
    if fresh_output:
        if out_dir.exists() or out_dir.is_symlink():
            raise ReportError(f"fresh report output already exists: {out_dir}; choose a new directory")
        if not out_dir.parent.is_dir():
            raise ReportError(f"fresh report output needs an existing parent directory: {out_dir.parent}")
        if markdown_path is not None:
            # Compare the supplied paths without following links or collapsing
            # parent traversal. Do not silently redirect a misspelled target.
            if markdown_path.parent.absolute().parts != out_dir.absolute().parts:
                raise ReportError("fresh report Markdown output must be directly inside the output directory")
            raw = os.fspath(results_md)
            separators = tuple(sep for sep in (os.sep, os.altsep) if sep)
            if raw.endswith(separators + tuple(sep + "." for sep in separators)):
                raise ReportError("fresh report Markdown output must be a file path, not a directory")

    if not predictions_dir.is_dir():
        raise ReportError(f"predictions dir not found: {predictions_dir}")
    if bootstrap_resamples < 100:
        raise ReportError(f"bootstrap_resamples must be >= 100, got {bootstrap_resamples}")
    if not 0.0 < bootstrap_alpha < 1.0:
        raise ReportError(f"bootstrap alpha must be in (0, 1), got {bootstrap_alpha}")
    if not 0.0 < conformal_alpha < 1.0:
        raise ReportError(f"conformal alpha must be in (0, 1), got {conformal_alpha}")

    cells = collect_cells(predictions_dir)
    sorted_keys = _expected_cell_keys(cells)

    fig_dir = out_dir / "figures"
    table_path = out_dir / "table1.md"
    summary_path = out_dir / "summary.json"
    reliability_path = fig_dir / "calibration_reliability.png"
    risk_path = fig_dir / "selective_risk_curve.png"
    output_paths = (table_path, summary_path, reliability_path, risk_path)
    if markdown_path is not None:
        output_paths += (markdown_path,)
    _validate_render_destinations(output_paths, tuple(cell["path"] for cell in cells.values()))

    metrics_by_key: dict[tuple, dict] = {}
    for key in sorted(cells):
        cell = cells[key]
        metrics_by_key[key] = compute_cell_metrics(
            cell["y_true"], cell["y_prob"],
            n_resamples=bootstrap_resamples, alpha=bootstrap_alpha, seed=bootstrap_seed,
            conformal_alpha=conformal_alpha, conformal_seed=conformal_seed)
    missing = [k for k in sorted_keys if k not in metrics_by_key]

    params = {"n_bins": N_BINS, "bin_strategy": BIN_STRATEGY,
              "fpr_primary": FPR_PRIMARY, "fpr_secondary": FPR_SECONDARY,
              "risk_coverages": list(RISK_COVERAGES),
              "conformal_alpha": conformal_alpha, "conformal_seed": conformal_seed,
              "bootstrap_resamples": bootstrap_resamples, "bootstrap_alpha": bootstrap_alpha,
              "bootstrap_seed": bootstrap_seed}

    # Figure inputs: reliability = first present cell; risk curves = first
    # (rung, regime) group, lowest seed per attack.
    primary_key = sorted(metrics_by_key)[0]
    group0 = (primary_key[0], primary_key[1])
    curves = []
    for attack in sorted({k[2] for k in metrics_by_key if k[:2] == group0}):
        k = min(q for q in metrics_by_key if q[:2] == group0 and q[2] == attack)
        m = metrics_by_key[k]
        if m["risk_coverage_curve"] is None:
            continue
        curves.append({"label": attack,
                       "xs": [e["coverage"] for e in m["risk_coverage_curve"]],
                       "ys": [e["risk"] for e in m["risk_coverage_curve"]]})
    backend = "matplotlib" if _has_matplotlib() else "stdlib"
    if backend == "matplotlib":
        rel_png = _reliability_png_mpl(primary_key, metrics_by_key[primary_key])
        risk_png = _risk_curve_png_mpl(
            f"{group0[0]} {group0[1]} (lowest seed per attack)", curves)
    else:
        rel_png = _reliability_png_stdlib(primary_key, metrics_by_key[primary_key])
        risk_png = _risk_curve_png_stdlib(f"{group0[0]} {group0[1]}", curves)

    if fresh_output:
        # The preflight above is advisory; the exclusive mkdir is the claim.
        try:
            out_dir.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise ReportError(f"fresh report output already exists: {out_dir}; choose a new directory") from exc
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_path.write_text(
        render_table1(sorted_keys, metrics_by_key, params), encoding="utf-8")
    reliability_path.write_bytes(rel_png)
    risk_path.write_bytes(risk_png)

    summary = {
        "contract": REPORT_CONTRACT,
        "params": params,
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__,
                     "parsec": _PACKAGE_VERSION,
                     "git_sha": _git_sha(),
                     "figure_backend": backend},
        "inputs": [{"file": cells[k]["path"].name, "sha256": _sha256_file(cells[k]["path"]),
                    "key": key_str(k), "n": metrics_by_key[k]["n"],
                    "calibrated": cells[k]["calibrated"],
                    "temperature": cells[k]["temperature"]}
                   for k in sorted(metrics_by_key)],
        "cells": {key_str(k): metrics_by_key[k] for k in sorted(metrics_by_key)},
        "missing_cells": [key_str(k) for k in missing],
        "figures": {
            "calibration_reliability": {"cell": key_str(primary_key),
                                        "path": "figures/calibration_reliability.png"},
            "selective_risk_curve": {"group": f"{group0[0]}/{group0[1]}",
                                     "attacks": [c["label"] for c in curves],
                                     "path": "figures/selective_risk_curve.png"}},
        "calibration_policy": (
            "Temperature, if embedded with logits, was fitted on a held-out "
            "calibration split upstream (Guo et al. 2017) and only applied here "
            "via calibration.calibrated_proba. Reporting never calls "
            "fit_temperature. Plain y_prob files are used as given."),
        "conformal_method": (
            f"Within-cell 50/50 split by seeded shuffle (seed {conformal_seed}), "
            f"threshold from the calibration half with the finite-sample "
            f"correction at alpha={conformal_alpha}; abstention iff |C(x)| != 1, "
            "measured on the test half."),
        "notes": ("not_run = no prediction file for that cell, no number claimed. "
                  "n/a = predictions exist but the metric is undefined there; "
                  "see per-cell status fields."),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if markdown_path is not None:
        if markdown_path.parent != Path("."):
            markdown_path.parent.mkdir(parents=True, exist_ok=True)
        table = table_path.read_text(encoding="utf-8")
        doc = (
            "# PARSEC results (rendered -- contract sections only)\n\n"
            "Status: RENDERED from per-example predictions by "
            f"`parsec.report` ({REPORT_CONTRACT}). This file carries the "
            "rendering contract and the rendered Table 1. It makes no "
            "interpretive claim: for the claim under test see "
            "`docs/novelty-claim.md`, for the estimators and decision rules "
            "see `PREREGISTRATION.md`.\n\n"
            "## Rendering contract\n\n"
            f"- Inputs: one `.npz` per (rung, regime, attack, seed) with "
            "`y_true`/`y_prob` (optionally `logits`+held-out `temperature`).\n"
            f"- `{NOT_RUN}` = no prediction file for that cell; no number is "
            "claimed. `n/a` = metric undefined for existing predictions.\n"
            "- Regenerate in a fresh output location, separate from archived "
            "results: `parsec-report --predictions <dir> --out report-output "
            "--results-md report-output/RESULTS.md`. Rendering replaces "
            "existing report files at the requested paths. Deterministic: "
            "same inputs + same params = byte-identical outputs.\n"
            "- Estimator parameters and figure provenance live in "
            "the output directory’s `summary.json` (`params`, `figures`, `versions`).\n\n"
            "## Table 1 (rendered)\n\n"
            + table + "\n"
            "## Figures (rendered)\n\n"
            "- `figures/calibration_reliability.png` -- reliability "
            "diagram (15 equal-width bins) for the first cell in sort order; "
            "bin counts partition the sample (audited in `summary.json`).\n"
            "- `figures/selective_risk_curve.png` -- risk vs coverage "
            "at 1% FPR, one line per attack (lowest seed).\n"
        )
        markdown_path.write_text(doc, encoding="utf-8")
    return summary
