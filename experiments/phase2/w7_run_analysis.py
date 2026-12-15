#!/usr/bin/env python3
"""Stage W7 — Local CPU Offline Analysis, Hypothesis Gates & Publication Figures.

Reads all archived ``.npz`` prediction archives under ``--pred-dir``
(``mbert_large_*``, ``deberta_large_*``, ``kev_fitted_*``, ``zs_surprisal.npz``,
``ext_desklib.npz``, ``ext_radar.npz``, optional ``h4_velocity*.npz``), imports
``parsec.metrics``, ``parsec.bootstrap``, ``parsec.calibration``,
``parsec.calibrators``, ``parsec.conformal``, ``parsec.shift_conformal``,
``parsec.manifest``, and ``parsec.report_p2``, and executes ALL Round 2 Council
Phase 2 evaluations:

  - Contamination Bar (``ext_desklib``): Enforces ``barred_from_raid_ood_claims``
    so RAID-trained external detectors are NEVER included in RAID OOD headlines,
    figures, or P2-F1/P2-F2 gates, and are evaluated OOD ONLY on unseen
    paraphrasers (OLMo-2 / Mistral), ESL, and MAGE.
  - Dual Raw vs. Inference-NFKC Unicode Audit (P0-2, arXiv:2610.00883):
    Compares raw ``eval`` vs ``eval_unicode_norm`` on ``homoglyph`` and
    ``zero_width_space`` attacks.
  - H1 (Scale Replication & Authentic ``kev_fitted``): Evaluates clean ID,
    clean OOD, DIPPER paraphrase, non-paraphrase attacks, native-academic
    negative control, and MAGE with transferred ``calib_conf`` 1% FPR threshold
    ``tau_cal`` alongside oracle operating points.
  - H2 (Bidirectional Multi-Dose Survival ``k=0..4``): Compares Global
    T-scaling, Platt, Dirichlet, Isotonic, Spline, Static QATS, and D-QATS on
    unseen ``OLMo-2-7B`` + ``Mistral-7B-v0.3`` trajectories, verifying dose
    Spearman rho, clean ``ECE_db`` drift, and monotonic abstention
    (``risk@cov0.8 < risk@cov1.0``).
  - H3 (SS-WCP P0-1 Guard & ALL 5 Nested Conformal Ablations): Fits style
    clusters with ``k_candidates=(4, 6)`` and ``min_human_stratum_size=250`` on
    ``calib_fit -> calib_conf`` (preventing ``tau = +inf`` Mondrian starvation
    at ``alpha=0.01``), evaluating ``global_split``, ``length_mcp_2505_05084``,
    ``ss_mcp_h3a``, ``ps_wcp_h3b``, and ``ss_wcp_full`` plus
    ``MahalanobisOODGate`` across 100% pure, 30%-mixed, and 10%-mixed streams
    and ESL + Native-Academic Negative Control.
  - H4 (Optional Manifold Contraction Velocity): Evaluates ``h4_velocity*.npz``
    on disjoint ``calib_vel -> eval_vel`` and optional ``w6_pilot_report.json``.
  - Statistical Rigor: ``source_id``-clustered paired bootstrap
    (``n_resamples=2000``, ``seed=0``, overridable via ``--n-resamples``) and
    Holm-Bonferroni FWER (``alpha=0.05``) across all confirmatory p-values,
    producing structured verdicts for Gates ``P2-F1``..``P2-F7``.

Writes wall-clock-free, deterministic RFC 8259 strict JSON ``summary_p2.json``,
Markdown tables (``table_main.md``, ``table_esl.md``, ``table_survival.md``,
``table_defenses.md``), SHA-256 ``manifest_p2.json``, and publication
matplotlib figures (when ``matplotlib`` is installed) under
``--out-dir/figures/``.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Ensure local src/ and experiments/phase2/ are importable when run from repo root or dynamically loaded
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
_PHASE2_EXP_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_PHASE2_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_PHASE2_EXP_DIR))

import make_figures_p2 as p2_figs  # noqa: E402
from parsec import bootstrap as p_boot  # noqa: E402
from parsec import calibration as p_cal  # noqa: E402
from parsec import calibrators as p_cals  # noqa: E402
from parsec import conformal as p_conf  # noqa: E402
from parsec import manifest as p_man  # noqa: E402
from parsec import metrics as p_met  # noqa: E402
from parsec import report_p2 as p_report2  # noqa: E402
from parsec import shift_conformal as p_sconf  # noqa: E402


# Canonical 5 nested conformal ablations (Round 2 Council spec)
CONFORMAL_ABLATIONS: Tuple[Tuple[str, Dict[str, bool]], ...] = (
    (
        "global_split",
        {"use_style_mondrian": False, "use_length_mcp": False, "use_density_weights": False},
    ),
    (
        "length_mcp_2505_05084",
        {"use_style_mondrian": False, "use_length_mcp": True, "use_density_weights": False},
    ),
    (
        "ss_mcp_h3a",
        {"use_style_mondrian": True, "use_length_mcp": False, "use_density_weights": False},
    ),
    (
        "ps_wcp_h3b",
        {"use_style_mondrian": False, "use_length_mcp": False, "use_density_weights": True},
    ),
    (
        "ss_wcp_full",
        {"use_style_mondrian": True, "use_length_mcp": False, "use_density_weights": True},
    ),
)

STYLE_K_CANDIDATES: Tuple[int, ...] = (4, 6)
NATIVE_CTRL_GROUPS = ("persuade_native", "native_locness")
NATIVE_CTRL_RAID_DOMAINS = ("abstracts", "poetry")
UNICODE_ATTACKS = ("homoglyph", "zero_width_space")
RAID_OOD_STRATA = ("eval_clean_ood", "eval_dipper_paraphrase", "eval_non_paraphrase_attacks")
ALLOWED_OOD_EVALS_BARRED = ("unseen_paraphrasers", "esl", "mage")

_FORBIDDEN_CORE_IMPORTS = {
    "torch",
    "transformers",
    "sklearn",
    "scikit_learn",
    "scipy",
    "pandas",
    "datasets",
    "vllm",
    "peft",
    "tensorflow",
    "jax",
}
_PHASE2_STRICT_NO_MPL_FILES = {
    "report_p2.py",
    "calibrators.py",
    "dqats.py",
    "shift_conformal.py",
    "ss_wcp.py",
}
_ALLOWED_CORE_LAZY_EXTRAS = {
    "data.py": {"yaml"},
    "report.py": {"matplotlib"},
}
PHASE2_STORAGE_LIMIT_BYTES = 50_000_000  # The preregistered limit is in decimal MB.
_REQUIRED_IGNORED_P2_DIRS = (
    "results/phase2/embeddings",
    "results/phase2/checkpoints",
    "results/phase2/data",
    "results/phase2/trajectories",
)
_FORBIDDEN_WEIGHT_SUFFIXES = (
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".onnx",
    ".h5",
)
_FROZEN_P1_FILES = (
    "PREREGISTRATION.md",
    "docs/RESULTS.md",
    "docs/prior-art.md",
    "docs/novelty-claim.md",
    "docs/conformal-boundaries.md",
    "docs/data-card.md",
    "docs/cards",
    "docs/paper/paper.md",
    "configs/README.md",
    "configs/attack_matrix.yaml",
    "configs/base_corpus.yaml",
    "configs/splits.yaml",
    "experiments/compute_metrics.py",
    "experiments/j10_render.py",
    "src/parsec/report.py",
    "src/parsec/cli.py",
    "src/parsec/calibration.py",
    "src/parsec/conformal.py",
    "src/parsec/data.py",
    "src/parsec/manifest.py",
    "results/by_cell.json",
    "results/calibration_eval_manifest.json",
    "results/figures",
    "results/kev_probs_v0.json",
    "results/kev_probs_v1.json",
    "results/kev_probs_v2.json",
    "results/kev_throughput.json",
    "results/manifest_p1.json",
    "results/mbert_probs_seed42.json",
    "results/mbert_probs_seed1337.json",
    "results/mbert_probs_seed2026.json",
    "results/mbert_throughput.json",
    "results/parsec_slice_manifest.json",
    "results/partition.json",
    "results/predictions",
    "results/summary.json",
    "results/table1.md",
)


def log(msg: str) -> None:
    print(f"[w7_analyze] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Strict JSON & formatting utilities (wall-clock-free, RFC 8259 compliant)
# ---------------------------------------------------------------------------

def _json_clean(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [_json_clean(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    raise TypeError(f"unsupported JSON type: {type(obj)!r}")


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "n/a"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(f):
        return "n/a"
    return f"{f:.{decimals}f}"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(r)) + " |")
    return "\n".join(lines)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_npz_archive(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as d:
        out: Dict[str, Any] = {k: d[k] for k in d.files}
    meta = json.loads(str(out["metadata_json"].item())) if "metadata_json" in out else {}
    out["meta"] = meta
    out["file"] = path.name
    out["sha256"] = _file_sha256(path)
    return out


# ---------------------------------------------------------------------------
# Metric, bootstrap & stream helpers
# ---------------------------------------------------------------------------

def _safe_cluster_ci(
    stat_fn,
    data: Tuple[np.ndarray, ...],
    source_ids: np.ndarray,
    n_resamples: int,
    seed: int = 0,
) -> Dict[str, Any]:
    try:
        res = p_boot.cluster_bootstrap_ci(
            stat_fn,
            data,
            cluster_ids=source_ids,
            n_resamples=max(100, int(n_resamples)),
            alpha=0.05,
            seed=seed,
        )
        res["status"] = "ok"
        return res
    except ValueError as exc:
        return {
            "point": None,
            "lo": None,
            "hi": None,
            "n_resamples": int(n_resamples),
            "n_usable": 0,
            "alpha": 0.05,
            "seed": int(seed),
            "status": f"failed: {exc}",
        }


def _safe_paired_diff_ci(
    stat_fn,
    data_a: Tuple[np.ndarray, ...],
    data_b: Tuple[np.ndarray, ...],
    source_ids: np.ndarray,
    n_resamples: int,
    seed: int = 0,
) -> Dict[str, Any]:
    try:
        res = p_boot.paired_bootstrap_diff_ci(
            stat_fn,
            data_a,
            data_b,
            cluster_ids=source_ids,
            n_resamples=max(100, int(n_resamples)),
            alpha=0.05,
            seed=seed,
        )
        res["status"] = "ok"
        return res
    except ValueError as exc:
        return {
            "point_a": None,
            "point_b": None,
            "diff_point": None,
            "lo": None,
            "hi": None,
            "p_two_sided": None,
            "p_greater": None,
            "p_less": None,
            "n_resamples": int(n_resamples),
            "n_usable": 0,
            "alpha": 0.05,
            "seed": int(seed),
            "status": f"failed: {exc}",
        }


def _unpaired_cluster_diff_ci(
    stat_fn,
    data_a: Tuple[np.ndarray, ...],
    src_a: np.ndarray,
    data_b: Tuple[np.ndarray, ...],
    src_b: np.ndarray,
    n_resamples: int,
    seed: int = 0,
) -> Dict[str, Any]:
    """Paired-by-shared-source_id if possible, else two-sample cluster bootstrap."""
    # Check if both arms share exact row alignment
    if len(src_a) == len(src_b) and np.array_equal(src_a, src_b):
        return _safe_paired_diff_ci(stat_fn, data_a, data_b, src_a, n_resamples=n_resamples, seed=seed)

    # Check shared source_ids for cluster-paired resampling
    shared = sorted(set(src_a.tolist()) & set(src_b.tolist()))
    n_res = max(100, int(n_resamples))
    rng = np.random.default_rng(seed)

    if len(shared) >= 5:
        idx_a_by_s = {s: np.flatnonzero(src_a == s) for s in shared}
        idx_b_by_s = {s: np.flatnonzero(src_b == s) for s in shared}
        k = len(shared)
        diffs = np.empty(n_res, dtype=float)
        for i in range(n_res):
            chosen = rng.integers(0, k, size=k)
            ia = np.concatenate([idx_a_by_s[shared[c]] for c in chosen])
            ib = np.concatenate([idx_b_by_s[shared[c]] for c in chosen])
            diffs[i] = float(stat_fn(*[arr[ia] for arr in data_a])) - float(
                stat_fn(*[arr[ib] for arr in data_b])
            )
        n_clusters = k
    else:
        uniq_a = np.unique(src_a)
        uniq_b = np.unique(src_b)
        rows_a = [np.flatnonzero(src_a == s) for s in uniq_a]
        rows_b = [np.flatnonzero(src_b == s) for s in uniq_b]
        na, nb = len(rows_a), len(rows_b)
        if na == 0 or nb == 0:
            return {"status": "failed: empty clusters", "p_two_sided": None}
        diffs = np.empty(n_res, dtype=float)
        for i in range(n_res):
            ca = rng.integers(0, na, size=na)
            cb = rng.integers(0, nb, size=nb)
            ia = np.concatenate([rows_a[c] for c in ca])
            ib = np.concatenate([rows_b[c] for c in cb])
            diffs[i] = float(stat_fn(*[arr[ia] for arr in data_a])) - float(
                stat_fn(*[arr[ib] for arr in data_b])
            )
        n_clusters = min(na, nb)

    ok = diffs[~np.isnan(diffs)]
    if ok.size == 0:
        return {"status": "failed: all NaN", "p_two_sided": None}
    point_a = float(stat_fn(*data_a))
    point_b = float(stat_fn(*data_b))
    lo, hi = np.percentile(ok, [2.5, 97.5])
    n_ok = int(ok.size)
    p_greater = float((1 + int(np.sum(ok <= 0.0))) / (n_ok + 1))
    p_less = float((1 + int(np.sum(ok >= 0.0))) / (n_ok + 1))
    p_two_sided = float(min(1.0, 2.0 * min(p_greater, p_less)))
    return {
        "status": "ok",
        "point_a": point_a,
        "point_b": point_b,
        "diff_point": float(point_a - point_b),
        "lo": float(lo),
        "hi": float(hi),
        "p_two_sided": p_two_sided,
        "p_greater": p_greater,
        "p_less": p_less,
        "n_resamples": n_res,
        "n_usable": n_ok,
        "n_clusters": int(n_clusters),
        "alpha": 0.05,
        "seed": int(seed),
    }


def _eval_core_metrics(
    y: np.ndarray,
    p: np.ndarray,
    tau_cal: float,
    source_ids: np.ndarray,
    n_resamples: int,
    seed: int = 0,
) -> Dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    ece_db = float(p_met.expected_calibration_error(y, p, n_bins=15, debias=True))
    brier = float(p_met.brier_score(y, p))
    murphy = p_met.brier_decomposition(y, p, n_bins=15)
    has_both = bool((y == 0).any() and (y == 1).any())
    au = float(p_met.auroc(y, p)) if has_both else float("nan")
    ap = float(p_met.average_precision(y, p)) if has_both else float("nan")

    trans_100 = p_met.eval_at_fixed_threshold(y, p, tau=tau_cal, coverage=None)
    trans_80 = p_met.eval_at_fixed_threshold(y, p, tau=tau_cal, coverage=0.8)
    try:
        oracle_100 = p_met.selective_risk_coverage(y, p, target_fpr=0.01, coverage=None)
    except ValueError:
        oracle_100 = {
            "tau": float("nan"),
            "target_fpr": 0.01,
            "coverage": 1.0,
            "risk": float("nan"),
            "fpr": float("nan"),
            "tpr": float("nan"),
            "n_retained": int(len(y)),
            "n_total": int(len(y)),
        }
    aurc_val = float(p_met.aurc(y, p, tau=tau_cal))

    ece_ci = _safe_cluster_ci(
        lambda yy, pp: p_met.expected_calibration_error(yy, pp, n_bins=15, debias=True),
        (y, p),
        source_ids=source_ids,
        n_resamples=n_resamples,
        seed=seed,
    )
    return {
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "auroc": au,
        "average_precision": ap,
        "ece_db": ece_db,
        "ece_db_ci": ece_ci,
        "brier": brier,
        "murphy": murphy,
        "aurc": aurc_val,
        "transferred_tau": p_sconf.encode_tau_json(tau_cal),
        "transferred_1pct": trans_100,
        "transferred_1pct_cov80": trans_80,
        "oracle_1pct": oracle_100,
    }


def _build_mixed_stream(
    idx_clean: np.ndarray,
    idx_para: np.ndarray,
    contamination_rate: float,
    seed: int = 20261204,
) -> Tuple[np.ndarray, float]:
    """Construct deterministic pure (1.0) or mixed (0.30, 0.10) paraphrase+clean eval streams."""
    if contamination_rate >= 0.999:
        return np.sort(idx_para), 1.0
    rng = np.random.default_rng(seed + int(round(contamination_rate * 1000)))
    max_total = int(
        min(
            len(idx_clean) / max(1.0 - contamination_rate, 1e-6),
            len(idx_para) / max(contamination_rate, 1e-6),
        )
    )
    max_total = max(2, max_total)
    n_para = min(len(idx_para), max(1, int(round(max_total * contamination_rate))))
    n_clean = min(len(idx_clean), max(1, max_total - n_para))
    sel_p = rng.choice(idx_para, size=n_para, replace=False)
    sel_c = rng.choice(idx_clean, size=n_clean, replace=False)
    combined = np.sort(np.concatenate([sel_c, sel_p]))
    actual_rate = float(n_para / float(n_para + n_clean))
    return combined, actual_rate


def _align_diveye_features(
    run_doc_ids: np.ndarray,
    zs_archive: Optional[Dict[str, Any]],
    run_split_names: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    n = len(run_doc_ids)
    if zs_archive is None or "diveye_features" not in zs_archive:
        return np.zeros((n, 10), dtype=np.float32), False
    z_ids = zs_archive["doc_ids"].astype(str)
    z_feats = zs_archive["diveye_features"].astype(np.float32)
    z_splits = zs_archive["split_names"].astype(str) if "split_names" in zs_archive else None
    if (
        len(z_ids) == n
        and np.array_equal(z_ids, run_doc_ids.astype(str))
        and (run_split_names is None or z_splits is None or np.array_equal(z_splits, run_split_names.astype(str)))
    ):
        return z_feats, True
    out = np.zeros((n, z_feats.shape[1]), dtype=np.float32)
    matched = 0
    if run_split_names is not None and z_splits is not None:
        pair_lookup = {
            (sp, did): idx for idx, (sp, did) in enumerate(zip(z_splits.tolist(), z_ids.tolist()))
        }
        id_lookup = {did: idx for idx, did in enumerate(z_ids.tolist())}
        for i, (sp, did) in enumerate(zip(run_split_names.astype(str).tolist(), run_doc_ids.astype(str).tolist())):
            pos = pair_lookup.get((sp, did))
            if pos is None:
                pos = id_lookup.get(did)
            if pos is not None:
                out[i] = z_feats[pos]
                matched += 1
    else:
        lookup = {did: idx for idx, did in enumerate(z_ids.tolist())}
        for i, did in enumerate(run_doc_ids.astype(str).tolist()):
            pos = lookup.get(did)
            if pos is not None:
                out[i] = z_feats[pos]
                matched += 1
    return out, matched > 0


# ---------------------------------------------------------------------------
# SS-WCP P0-1 Human-Stratum Guard Helper (calib_fit -> calib_conf)
# ---------------------------------------------------------------------------

def _fit_sswcp_guarded(
    use_style_mondrian: bool,
    use_length_mcp: bool,
    use_density_weights: bool,
    X_style_fit: np.ndarray,
    y_fit: np.ndarray,
    X_shift_fit: Optional[np.ndarray],
    X_shift_unlabeled: Optional[np.ndarray],
    tok_lens_fit: np.ndarray,
    k_candidates: Sequence[int] = STYLE_K_CANDIDATES,
    min_stratum_size: int = 250,
    min_human_stratum_size: int = 250,
    w_max: float = 10.0,
    n_folds: int = 5,
    seed: int = 0,
) -> Tuple[p_sconf.SSWCP, Dict[str, Any]]:
    """Fit SSWCP on ``calib_fit`` enforcing P0-1 human-only stratum size guard.

    For ``use_style_mondrian=True``, evaluates each candidate ``k`` in
    ``k_candidates`` (default ``(4, 6)``) and accepts a clustering only if EVERY
    stratum on ``calib_fit`` has total count ``>= min_stratum_size`` AND
    human-only (``y == 0``) count ``>= min_human_stratum_size``, preventing
    ``tau = +inf`` Mondrian starvation at ``alpha = 0.01``. Falls back cleanly
    to ``k = 1`` if no candidate satisfies both constraints.
    """
    if not use_style_mondrian:
        cp = p_sconf.SSWCP(
            use_style_mondrian=False,
            use_length_mcp=use_length_mcp,
            use_density_weights=use_density_weights,
            k_candidates=tuple(k_candidates),
            min_stratum_size=min_stratum_size,
            w_max=w_max,
            n_folds=n_folds,
            seed=seed,
        )
        cp.fit_structure(
            X_style_fit=X_style_fit,
            X_shift_fit=X_shift_fit,
            X_shift_unlabeled=X_shift_unlabeled,
            token_lengths_fit=tok_lens_fit,
        )
        return cp, {
            "k_candidates": [int(k) for k in k_candidates],
            "min_stratum_size": int(min_stratum_size),
            "min_human_stratum_size": int(min_human_stratum_size),
            "selected_k": 1 if not use_length_mcp else None,
            "human_stratum_guard_applicable": False,
        }

    human_mask = y_fit == 0
    candidate_records: Dict[str, Dict[str, Any]] = {}
    valid: List[Tuple[float, int, p_sconf.SSWCP, int, int]] = []

    for k in sorted({int(c) for c in k_candidates if int(c) >= 1}):
        cp_try = p_sconf.SSWCP(
            use_style_mondrian=True,
            use_length_mcp=False,
            use_density_weights=use_density_weights,
            k_candidates=(k,),
            min_stratum_size=min_stratum_size,
            w_max=w_max,
            n_folds=n_folds,
            seed=seed,
        )
        cp_try.fit_structure(
            X_style_fit=X_style_fit,
            X_shift_fit=X_shift_fit,
            X_shift_unlabeled=X_shift_unlabeled,
            token_lengths_fit=tok_lens_fit,
        )
        sm = cp_try.style_model_
        assert sm is not None
        labels_fit = p_sconf.assign_style_clusters(X_style_fit, sm)
        eff_k = int(sm["k"])
        tot_counts = np.bincount(labels_fit, minlength=eff_k)
        hum_counts = np.bincount(labels_fit[human_mask], minlength=eff_k)
        min_tot = int(tot_counts.min()) if tot_counts.size else 0
        min_hum = int(hum_counts.min()) if hum_counts.size else 0
        ok = (
            (not bool(sm["fallback_to_k1"]))
            and (eff_k == k)
            and (min_tot >= int(min_stratum_size))
            and (min_hum >= int(min_human_stratum_size))
        )
        candidate_records[str(k)] = {
            "effective_k": eff_k,
            "silhouette": float(sm["silhouette"]),
            "min_total_fit": min_tot,
            "min_human_fit": min_hum,
            "valid": bool(ok),
        }
        if ok:
            valid.append((float(sm["silhouette"]), k, cp_try, min_tot, min_hum))

    if valid:
        valid.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_sil, best_k, best_cp, min_tot, min_hum = valid[0]
        guard_info = {
            "k_candidates": [int(k) for k in k_candidates],
            "min_stratum_size": int(min_stratum_size),
            "min_human_stratum_size": int(min_human_stratum_size),
            "selected_k": int(best_k),
            "silhouette": float(best_sil),
            "min_total_fit_count": int(min_tot),
            "min_human_fit_count": int(min_hum),
            "fallback_to_k1": False,
            "human_stratum_guard_applicable": True,
            "candidates": candidate_records,
        }
        return best_cp, guard_info

    # Graceful fallback to k=1 when no candidate in k_candidates satisfies the P0-1 floor
    cp_fb = p_sconf.SSWCP(
        use_style_mondrian=True,
        use_length_mcp=False,
        use_density_weights=use_density_weights,
        k_candidates=(1,),
        min_stratum_size=1,
        w_max=w_max,
        n_folds=n_folds,
        seed=seed,
    )
    cp_fb.fit_structure(
        X_style_fit=X_style_fit,
        X_shift_fit=X_shift_fit,
        X_shift_unlabeled=X_shift_unlabeled,
        token_lengths_fit=tok_lens_fit,
    )
    guard_info = {
        "k_candidates": [int(k) for k in k_candidates],
        "min_stratum_size": int(min_stratum_size),
        "min_human_stratum_size": int(min_human_stratum_size),
        "selected_k": 1,
        "silhouette": 0.0,
        "min_total_fit_count": int(len(y_fit)),
        "min_human_fit_count": int(human_mask.sum()),
        "fallback_to_k1": True,
        "human_stratum_guard_applicable": True,
        "candidates": candidate_records,
    }
    return cp_fb, guard_info


def _risk_coverage_curve_points(
    y: np.ndarray,
    probs: np.ndarray,
    tau: float,
    conf: Optional[np.ndarray] = None,
    coverages: Sequence[float] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> Dict[str, Any]:
    """Compute deterministic selective risk-coverage curve points + scalar AURC."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = int(len(y_arr))
    if n == 0:
        return {"coverages": [], "risks": [], "aurc": float("nan")}
    c_arr = (
        np.maximum(p_arr, 1.0 - p_arr)
        if conf is None
        else np.asarray(conf, dtype=np.float64)
    )
    preds = (p_arr >= float(tau)).astype(int)
    errs = (preds != y_arr).astype(np.float64)
    order = np.argsort(-c_arr, kind="mergesort")
    errs_sorted = errs[order]

    cov_list: List[float] = []
    risk_list: List[float] = []
    for cov in coverages:
        k = max(1, min(n, int(np.ceil(float(cov) * n))))
        cov_list.append(float(cov))
        risk_list.append(float(np.mean(errs_sorted[:k])))
    aurc_val = float(p_met.aurc(y_arr, p_arr, conf=c_arr, tau=tau))
    return {"coverages": cov_list, "risks": risk_list, "aurc": aurc_val}


def _conformal_aurc_confidence(probs: np.ndarray, abstain: np.ndarray) -> np.ndarray:
    """Rank non-abstained confident items above abstained items for AURC."""
    base_conf = np.maximum(probs, 1.0 - probs)
    return np.where(abstain, base_conf - 1.0, base_conf)


# ---------------------------------------------------------------------------
# Dual Raw vs Inference-NFKC Unicode Audit (P0-2 arXiv:2610.00883)
# ---------------------------------------------------------------------------

def _analyze_unicode_norm_audit(
    doc_ids: np.ndarray,
    splits: np.ndarray,
    attacks: np.ndarray,
    y_all: np.ndarray,
    p_tscale: np.ndarray,
    tau_cal: float,
    src_all: np.ndarray,
    n_resamples: int,
) -> Dict[str, Any]:
    m_eval = splits == "eval"
    m_uni = splits == "eval_unicode_norm"
    if not m_uni.any():
        return {"available": False, "reason": "no eval_unicode_norm rows present"}

    by_attack: Dict[str, Any] = {}
    attack_specs = [
        ("homoglyph", attacks == "homoglyph"),
        ("zero_width_space", attacks == "zero_width_space"),
        ("combined", np.isin(attacks, list(UNICODE_ATTACKS))),
    ]
    for label, att_mask in attack_specs:
        mr = m_eval & att_mask
        mn = m_uni & att_mask
        if not mr.any() or not mn.any():
            continue
        raw_m = _eval_core_metrics(y_all[mr], p_tscale[mr], tau_cal, src_all[mr], n_resamples=n_resamples)
        nfkc_m = _eval_core_metrics(y_all[mn], p_tscale[mn], tau_cal, src_all[mn], n_resamples=n_resamples)

        # Align paired doc_ids (<id> vs <id>_nfkc) for paired cluster-bootstrap ECE delta
        raw_idx = np.flatnonzero(mr)
        nfkc_idx = np.flatnonzero(mn)
        nfkc_map = {str(doc_ids[i]).removesuffix("_nfkc"): i for i in nfkc_idx}
        pair_r, pair_n = [], []
        for i in raw_idx:
            j = nfkc_map.get(str(doc_ids[i]))
            if j is not None:
                pair_r.append(i)
                pair_n.append(j)
        paired_ece_diff = None
        if len(pair_r) >= 4:
            pr_arr = np.asarray(pair_r, dtype=int)
            pn_arr = np.asarray(pair_n, dtype=int)
            paired_ece_diff = _safe_paired_diff_ci(
                lambda yy, pp: p_met.expected_calibration_error(yy, pp, n_bins=15, debias=True),
                (y_all[pn_arr], p_tscale[pn_arr]),
                (y_all[pr_arr], p_tscale[pr_arr]),
                source_ids=src_all[pr_arr],
                n_resamples=n_resamples,
                seed=0,
            )

        def _delta(a: Any, b: Any) -> Optional[float]:
            if a is None or b is None:
                return None
            fa, fb = float(a), float(b)
            return float(fa - fb) if (np.isfinite(fa) and np.isfinite(fb)) else None

        by_attack[label] = {
            "raw": raw_m,
            "nfkc": nfkc_m,
            "n_paired": int(len(pair_r)),
            "delta_nfkc_minus_raw": {
                "ece_db": _delta(nfkc_m["ece_db"], raw_m["ece_db"]),
                "brier": _delta(nfkc_m["brier"], raw_m["brier"]),
                "auroc": _delta(nfkc_m["auroc"], raw_m["auroc"]),
                "tpr_1pct": _delta(nfkc_m["transferred_1pct"]["tpr"], raw_m["transferred_1pct"]["tpr"]),
                "fpr_1pct": _delta(nfkc_m["transferred_1pct"]["fpr"], raw_m["transferred_1pct"]["fpr"]),
                "risk_1pct": _delta(nfkc_m["transferred_1pct"]["risk"], raw_m["transferred_1pct"]["risk"]),
            },
            "paired_ece_diff_nfkc_minus_raw": paired_ece_diff,
        }

    return {
        "available": bool(by_attack),
        "attacks_evaluated": sorted(by_attack.keys()),
        "by_attack": by_attack,
    }


# ---------------------------------------------------------------------------
# Per-backbone run analysis (H1 + P0-2 + H2 + H3a + H3b)
# ---------------------------------------------------------------------------

def analyze_backbone_run(
    run: Dict[str, Any],
    zs_archive: Optional[Dict[str, Any]],
    n_resamples: int,
    min_stratum_size: int = 250,
    min_human_stratum_size: int = 250,
) -> Dict[str, Any]:
    meta = run["meta"]
    run_id = str(meta.get("run_id") or Path(run["file"]).stem)
    barred_raid_ood = p_report2.is_barred_from_raid_ood(run_id, meta)

    doc_ids = run["doc_ids"].astype(str)
    splits = run["split_names"].astype(str)
    attacks = run["attacks"].astype(str)
    domains = run["domains"].astype(str)
    is_ood = run["is_ood_generator"].astype(bool)
    dose_k = run["dose_k"].astype(int)
    paraphraser = run["paraphraser"].astype(str)
    esl_group = run["esl_group"].astype(str)
    edited = run["edited"].astype(int) if "edited" in run else np.zeros(len(doc_ids), dtype=int)
    cos_to_root = run["cos_to_root"].astype(np.float64) if "cos_to_root" in run else None
    y_all = run["y_true"].astype(int)
    z_all = run["logits"].astype(np.float64)
    src_all = run["source_ids"].astype(str)
    style_all = run["style_features"].astype(np.float64)

    has_pca = "pca32" in run
    diveye_all_f32, has_diveye = _align_diveye_features(doc_ids, zs_archive, run_split_names=splits)
    diveye_all = diveye_all_f32.astype(np.float64)

    m_cfit = splits == "calib_fit"
    m_cconf = splits == "calib_conf"
    m_eval = splits == "eval"
    m_ctraj = splits == "calib_traj"
    m_etraj = splits == "eval_traj"
    m_esl = splits == "esl"
    m_mage = splits == "mage"

    # Global temperature scaling strictly on calib_fit; tau_cal strictly on calib_conf
    t_fit = p_cal.fit_temperature(z_all[m_cfit], y_all[m_cfit])
    T_global = float(t_fit["temperature"])
    p_tscale = p_cal.calibrated_proba(z_all, T_global)
    tau_cal = float(p_met.threshold_at_fpr(y_all[m_cconf], p_tscale[m_cconf], target_fpr=0.01))

    # --- H1: Primary Eval Strata ---
    strata_masks = {
        "eval_clean_id": m_eval & (attacks == "none") & (~is_ood),
        "eval_clean_ood": m_eval & (attacks == "none") & ((y_all == 0) | is_ood),
        "eval_dipper_paraphrase": m_eval & (attacks == "paraphrase"),
        "eval_non_paraphrase_attacks": m_eval & (~np.isin(attacks, ["none", "paraphrase"])),
        "eval_native_academic_ctrl": m_eval
        & (attacks == "none")
        & (y_all == 0)
        & np.isin(domains, list(NATIVE_CTRL_RAID_DOMAINS)),
        "mage_ood": m_mage,
    }
    h1_strata: Dict[str, Any] = {}
    for sname, smask in strata_masks.items():
        if int(smask.sum()) == 0:
            continue
        entry = _eval_core_metrics(
            y_all[smask], p_tscale[smask], tau_cal, src_all[smask], n_resamples=n_resamples
        )
        is_raid_ood_stratum = sname in RAID_OOD_STRATA
        if barred_raid_ood and is_raid_ood_stratum:
            entry["excluded_from_raid_ood_claims"] = True
            entry["raid_contamination_bar"] = "trained_on_raid"
        elif sname == "mage_ood":
            entry["excluded_from_raid_ood_claims"] = False
            entry["allowed_ood_eval"] = True
        h1_strata[sname] = entry

    # Paired/cluster bootstrap degradation test: DIPPER paraphrase vs clean ID (for P2-F1)
    h1_para_vs_clean = None
    m_cid = strata_masks["eval_clean_id"]
    m_dip = strata_masks["eval_dipper_paraphrase"]
    if m_cid.any() and m_dip.any() and not barred_raid_ood:
        h1_para_vs_clean = _unpaired_cluster_diff_ci(
            lambda yy, pp: p_met.expected_calibration_error(yy, pp, n_bins=15, debias=True),
            (y_all[m_dip], p_tscale[m_dip]),
            src_all[m_dip],
            (y_all[m_cid], p_tscale[m_cid]),
            src_all[m_cid],
            n_resamples=n_resamples,
            seed=0,
        )

    # --- P0-2: Dual Raw vs Inference-NFKC Unicode Normalization Audit ---
    unicode_audit = _analyze_unicode_norm_audit(
        doc_ids=doc_ids,
        splits=splits,
        attacks=attacks,
        y_all=y_all,
        p_tscale=p_tscale,
        tau_cal=tau_cal,
        src_all=src_all,
        n_resamples=n_resamples,
    )

    # --- H2: Bidirectional Multi-Dose Survival & D-QATS vs 6 Baselines ---
    # Structural/rhythm dose features: DivEye surprisal-rhythm + |logit| (never lexical n-grams)
    if has_diveye:
        dose_feats_all = np.column_stack([diveye_all, np.abs(z_all)])
    else:
        dose_feats_all = np.column_stack([style_all[:, [3, 4, 5, 6, 7, 9]], np.abs(z_all)])

    h2_results: Dict[str, Any] = {"available": False}
    if int(m_ctraj.sum()) > 0 and int(m_etraj.sum()) > 0:
        cal_h2_mask = m_cfit | m_ctraj
        platt_p = p_cals.fit_platt(z_all[cal_h2_mask], y_all[cal_h2_mask])
        z2d = np.column_stack([-0.5 * z_all, 0.5 * z_all])
        dir_p = p_cals.fit_dirichlet(z2d[cal_h2_mask], y_all[cal_h2_mask])
        iso_p = p_cals.fit_isotonic(p_tscale[cal_h2_mask], y_all[cal_h2_mask])
        spl_p = p_cals.fit_spline(z_all[cal_h2_mask], y_all[cal_h2_mask])
        sqats_p = p_cals.fit_static_qats(z_all[cal_h2_mask], y_all[cal_h2_mask])
        dqats_p = p_cals.fit_dqats(
            z_all[cal_h2_mask],
            y_all[cal_h2_mask],
            dose_feats_all[cal_h2_mask],
            dose_k[cal_h2_mask].astype(np.float64),
        )

        p_platt = p_cals.apply_platt(z_all, platt_p)
        p_dir = p_cals.apply_dirichlet(z2d, dir_p)
        p_iso = p_cals.apply_isotonic(p_tscale, iso_p)
        p_spl = p_cals.apply_spline(z_all, spl_p)
        p_sqats = p_cals.apply_static_qats(z_all, sqats_p)
        dqats_diag = p_cals.apply_dqats_with_diagnostics(z_all, dose_feats_all, dqats_p)
        p_dqats = np.asarray(dqats_diag["probs"], dtype=np.float64)
        d_hat_all = np.asarray(dqats_diag["d_hat"], dtype=np.float64)

        # Unseen OOD paraphrasers (OLMo-2-7B + Mistral-7B-v0.3) + root k=0
        ood_traj_mask = m_etraj & np.isin(paraphraser, ["root", "olmo2", "mistral"])
        if not ood_traj_mask.any():
            ood_traj_mask = m_etraj

        rho_transfer = float(
            p_met.spearman_rank_corr(d_hat_all[ood_traj_mask], dose_k[ood_traj_mask].astype(np.float64))
        )

        by_calibrator: Dict[str, Any] = {}
        root_k0_mask = m_etraj & (dose_k == 0)
        for cname, cprobs in [
            ("global_tscale", p_tscale),
            ("platt", p_platt),
            ("dirichlet", p_dir),
            ("isotonic", p_iso),
            ("spline", p_spl),
            ("static_qats", p_sqats),
            ("dqats", p_dqats),
        ]:
            c_tau = float(p_met.threshold_at_fpr(y_all[m_cconf], cprobs[m_cconf], target_fpr=0.01))
            per_k: Dict[str, Any] = {}
            for kv in range(5):
                km = ood_traj_mask & (dose_k == kv)
                if int(km.sum()) == 0:
                    continue
                per_k[f"k{kv}"] = _eval_core_metrics(
                    y_all[km], cprobs[km], c_tau, src_all[km], n_resamples=n_resamples
                )
            per_para: Dict[str, Any] = {}
            per_para_k: Dict[str, Dict[str, Any]] = {}
            for pname in ("olmo2", "mistral"):
                pm = m_etraj & (paraphraser == pname)
                if int(pm.sum()) > 0:
                    per_para[pname] = _eval_core_metrics(
                        y_all[pm], cprobs[pm], c_tau, src_all[pm], n_resamples=n_resamples
                    )
                    if cname in ("global_tscale", "platt", "static_qats", "dqats"):
                        pk_dict: Dict[str, Any] = {}
                        if "k0" in per_k:
                            pk_dict["k0"] = per_k["k0"]
                        elif int(root_k0_mask.sum()) > 0:
                            pk_dict["k0"] = _eval_core_metrics(
                                y_all[root_k0_mask],
                                cprobs[root_k0_mask],
                                c_tau,
                                src_all[root_k0_mask],
                                n_resamples=n_resamples,
                            )
                        for kv in range(1, 5):
                            pkm = pm & (dose_k == kv)
                            if int(pkm.sum()) > 0:
                                pk_dict[f"k{kv}"] = _eval_core_metrics(
                                    y_all[pkm], cprobs[pkm], c_tau, src_all[pkm], n_resamples=n_resamples
                                )
                        per_para_k[pname] = pk_dict
            clean_id_ece = (
                float(p_met.expected_calibration_error(y_all[m_cid], cprobs[m_cid], n_bins=15, debias=True))
                if m_cid.any()
                else float("nan")
            )
            by_calibrator[cname] = {
                "tau_cal": p_sconf.encode_tau_json(c_tau),
                "clean_id_ece_db": clean_id_ece,
                "overall_ood_traj": _eval_core_metrics(
                    y_all[ood_traj_mask],
                    cprobs[ood_traj_mask],
                    c_tau,
                    src_all[ood_traj_mask],
                    n_resamples=n_resamples,
                ),
                "by_dose_k": per_k,
                "by_paraphraser": per_para,
                "by_paraphraser_dose_k": per_para_k,
            }

        # Optional BGE semantic cosine similarity cos(x_0, x_k) summary per paraphraser & dose_k
        bge_cos_summary: Dict[str, Dict[str, Any]] = {}
        if cos_to_root is not None:
            for pname in ("olmo2", "mistral", "pooled"):
                p_rec: Dict[str, Any] = {}
                for kv in range(5):
                    if kv == 0:
                        cm = root_k0_mask
                    elif pname == "pooled":
                        cm = ood_traj_mask & (dose_k == kv)
                    else:
                        cm = m_etraj & (paraphraser == pname) & (dose_k == kv)
                    vals = cos_to_root[cm]
                    vals = vals[np.isfinite(vals)]
                    if vals.size > 0:
                        p_rec[f"k{kv}"] = {
                            "mean": float(np.mean(vals)),
                            "p25": float(np.percentile(vals, 25)),
                            "p75": float(np.percentile(vals, 75)),
                            "n": int(vals.size),
                        }
                if p_rec:
                    bge_cos_summary[pname] = p_rec

        # H2 diagnostics: clean ECE drift, monotonic abstention (risk@cov0.8 < risk@cov1.0), relative gains
        ts_clean_ece = by_calibrator["global_tscale"]["clean_id_ece_db"]
        dq_clean_ece = by_calibrator["dqats"]["clean_id_ece_db"]
        clean_ece_drift = (
            float(dq_clean_ece - ts_clean_ece)
            if (np.isfinite(dq_clean_ece) and np.isfinite(ts_clean_ece))
            else float("nan")
        )

        dq_by_k = by_calibrator["dqats"]["by_dose_k"]
        mono_checks: Dict[str, bool] = {}
        for ktag in ("k1", "k2"):
            if ktag in dq_by_k:
                r10 = dq_by_k[ktag]["transferred_1pct"]["risk"]
                r08 = dq_by_k[ktag]["transferred_1pct_cov80"]["risk"]
                mono_checks[ktag] = bool(np.isfinite(r08) and np.isfinite(r10) and r08 < r10)
        ov_r10 = by_calibrator["dqats"]["overall_ood_traj"]["transferred_1pct"]["risk"]
        ov_r08 = by_calibrator["dqats"]["overall_ood_traj"]["transferred_1pct_cov80"]["risk"]
        mono_overall = bool(np.isfinite(ov_r08) and np.isfinite(ov_r10) and ov_r08 < ov_r10)
        mono_k12 = all(mono_checks.values()) if mono_checks else mono_overall

        ece_t = by_calibrator["global_tscale"]["overall_ood_traj"]["ece_db"]
        brier_t = by_calibrator["global_tscale"]["overall_ood_traj"]["brier"]
        ece_sq = by_calibrator["static_qats"]["overall_ood_traj"]["ece_db"]
        ece_dq = by_calibrator["dqats"]["overall_ood_traj"]["ece_db"]
        brier_dq = by_calibrator["dqats"]["overall_ood_traj"]["brier"]

        rel_ece_vs_temp = float((ece_t - ece_dq) / max(ece_t, 1e-12))
        rel_brier_vs_temp = float((brier_t - brier_dq) / max(brier_t, 1e-12))
        rel_ece_vs_sqats = float((ece_sq - ece_dq) / max(ece_sq, 1e-12))

        diff_vs_tscale_ece = _safe_paired_diff_ci(
            lambda yy, pp: p_met.expected_calibration_error(yy, pp, n_bins=15, debias=True),
            (y_all[ood_traj_mask], p_dqats[ood_traj_mask]),
            (y_all[ood_traj_mask], p_tscale[ood_traj_mask]),
            source_ids=src_all[ood_traj_mask],
            n_resamples=n_resamples,
            seed=0,
        )
        diff_vs_tscale_brier = _safe_paired_diff_ci(
            p_met.brier_score,
            (y_all[ood_traj_mask], p_dqats[ood_traj_mask]),
            (y_all[ood_traj_mask], p_tscale[ood_traj_mask]),
            source_ids=src_all[ood_traj_mask],
            n_resamples=n_resamples,
            seed=0,
        )
        diff_vs_sqats_ece = _safe_paired_diff_ci(
            lambda yy, pp: p_met.expected_calibration_error(yy, pp, n_bins=15, debias=True),
            (y_all[ood_traj_mask], p_dqats[ood_traj_mask]),
            (y_all[ood_traj_mask], p_sqats[ood_traj_mask]),
            source_ids=src_all[ood_traj_mask],
            n_resamples=n_resamples,
            seed=0,
        )
        h2_results = {
            "available": True,
            "allowed_ood_eval": True,
            "dose_transfer_spearman_rho": rho_transfer,
            "clean_id_ece_tscale": ts_clean_ece,
            "clean_id_ece_dqats": dq_clean_ece,
            "clean_ece_drift": clean_ece_drift,
            "monotonic_abstention_by_k": mono_checks,
            "monotonic_abstention_overall": mono_overall,
            "monotonic_abstention_k12": mono_k12,
            "rel_ece_vs_temp": rel_ece_vs_temp,
            "rel_brier_vs_temp": rel_brier_vs_temp,
            "rel_ece_vs_static_qats": rel_ece_vs_sqats,
            "by_calibrator": by_calibrator,
            "bge_cosine_by_paraphraser_dose_k": bge_cos_summary,
            "paired_diff_dqats_minus_tscale_ece": diff_vs_tscale_ece,
            "paired_diff_dqats_minus_tscale_brier": diff_vs_tscale_brier,
            "paired_diff_dqats_minus_sqats_ece": diff_vs_sqats_ece,
        }
        p_for_h3 = p_dqats
    else:
        p_for_h3 = p_tscale
        p_dqats = None

    # --- H3: Unified Composed SS-WCP & ALL 5 Nested Ablations (calib_fit -> calib_conf -> eval) ---
    style_base = style_all[:, [3, 4, 5, 6, 7, 9]]
    style_cluster_feats = (
        np.column_stack([style_base, diveye_all[:, :8]]) if has_diveye else style_base
    )
    tok_lens = style_all[:, 2]
    if has_pca and has_diveye:
        shift_feats = np.column_stack([run["pca32"].astype(np.float64), diveye_all])
    elif has_pca:
        shift_feats = run["pca32"].astype(np.float64)
    elif has_diveye:
        shift_feats = np.column_stack([style_base, diveye_all, np.abs(z_all)])
    else:
        shift_feats = np.column_stack([style_base, np.abs(z_all)])

    h3_results: Dict[str, Any] = {
        "p0_1_guard_config": {
            "k_candidates": list(STYLE_K_CANDIDATES),
            "min_stratum_size": int(min_stratum_size),
            "min_human_stratum_size": int(min_human_stratum_size),
        }
    }

    # --- H3a: ESL Fairness (alpha=0.01) + Native-Academic Negative Control across ALL 5 ablations ---
    if int(m_esl.sum()) > 0:
        h3a_out: Dict[str, Any] = {}
        neg_persuade_mask = m_esl & (esl_group == "persuade_native")
        neg_locness_mask = m_esl & (esl_group == "native_locness")
        neg_raid_mask = (
            m_eval
            & (attacks == "none")
            & (y_all == 0)
            & np.isin(domains, list(NATIVE_CTRL_RAID_DOMAINS))
        )
        neg_ctrl_mask = neg_persuade_mask | neg_locness_mask | neg_raid_mask
        clean_ai_mask = m_eval & (attacks == "none") & (y_all == 1)
        typo_ai_mask = m_eval & (attacks == "perplexity_misspelling") & (y_all == 1)

        esl_groups_present = set(esl_group[m_esl].tolist())
        ref_g: Optional[str] = None
        for cand_ref in NATIVE_CTRL_GROUPS:
            if cand_ref in esl_groups_present:
                ref_g = cand_ref
                break

        esl_pred_binary_by_variant: Dict[str, np.ndarray] = {}
        esl_abstain_by_variant: Dict[str, np.ndarray] = {}
        typo_fn_by_variant: Dict[str, float] = {}

        for vname, flags in CONFORMAL_ABLATIONS:
            cp, guard_info = _fit_sswcp_guarded(
                use_style_mondrian=flags["use_style_mondrian"],
                use_length_mcp=flags["use_length_mcp"],
                use_density_weights=flags["use_density_weights"],
                X_style_fit=style_cluster_feats[m_cfit],
                y_fit=y_all[m_cfit],
                X_shift_fit=shift_feats[m_cfit],
                X_shift_unlabeled=shift_feats[m_esl],
                tok_lens_fit=tok_lens[m_cfit],
                k_candidates=STYLE_K_CANDIDATES,
                min_stratum_size=min_stratum_size,
                min_human_stratum_size=min_human_stratum_size,
                w_max=10.0,
                n_folds=5,
                seed=0,
            )
            cp.calibrate(
                probs_conf=p_for_h3[m_cconf],
                y_conf=y_all[m_cconf],
                X_style_conf=style_cluster_feats[m_cconf],
                X_shift_conf=shift_feats[m_cconf],
                token_lengths_conf=tok_lens[m_cconf],
                alpha=0.01,
                class_conditional_human_alpha=0.01,
            )
            # Record diagnostic min human count in calib_conf strata (post-hoc diagnostic only)
            summary_cp = cp.to_json_summary()
            hum_conf_counts = [
                int(v["human"]["n_conf"])
                for v in summary_cp["strata_thresholds"].values()
                if isinstance(v, dict) and "human" in v
            ]
            guard_info["min_human_conf_count"] = min(hum_conf_counts) if hum_conf_counts else None

            pred_esl = cp.predict(
                probs_eval=p_for_h3[m_esl],
                X_style_eval=style_cluster_feats[m_esl],
                X_shift_eval=shift_feats[m_esl],
                token_lengths_eval=tok_lens[m_esl],
            )
            esl_ai_pred = (pred_esl["pred"] == 1).astype(np.float64)
            esl_pred_binary_by_variant[vname] = esl_ai_pred
            esl_abstain_by_variant[vname] = np.asarray(pred_esl["abstain"], dtype=bool)

            disp = p_met.group_fpr_disparity(
                y_all[m_esl],
                esl_ai_pred,
                groups=esl_group[m_esl],
                tau=0.5,
                abstain_mask=pred_esl["abstain"],
                ref_group=ref_g,
            )
            # Worst FPR specifically among non-native ESL groups
            esl_only_fprs = [
                (gname, float(gval["fpr"]))
                for gname, gval in disp["groups"].items()
                if gname not in NATIVE_CTRL_GROUPS and np.isfinite(gval["fpr"])
            ]
            if esl_only_fprs:
                worst_esl_group, worst_esl_fpr = max(esl_only_fprs, key=lambda kv: (kv[1], kv[0]))
            else:
                worst_esl_group, worst_esl_fpr = disp["worst_group"], disp["worst_fpr"]

            # Negative control overall & per-subcohort
            neg_sub: Dict[str, Any] = {}
            for cname_nc, cmask in [
                ("persuade_native", neg_persuade_mask),
                ("native_locness", neg_locness_mask),
                ("raid_abstracts_poetry", neg_raid_mask),
            ]:
                if cmask.any():
                    pr_c = cp.predict(
                        probs_eval=p_for_h3[cmask],
                        X_style_eval=style_cluster_feats[cmask],
                        X_shift_eval=shift_feats[cmask],
                        token_lengths_eval=tok_lens[cmask],
                    )
                    neg_sub[cname_nc] = {
                        "n": int(cmask.sum()),
                        "abstain_rate": float(np.mean(pr_c["abstain"])),
                        "fpr": float(np.mean(pr_c["pred"] == 1)),
                        "unbounded_frac": float(pr_c["unbounded_frac"]),
                    }

            if neg_ctrl_mask.any():
                pred_neg = cp.predict(
                    probs_eval=p_for_h3[neg_ctrl_mask],
                    X_style_eval=style_cluster_feats[neg_ctrl_mask],
                    X_shift_eval=shift_feats[neg_ctrl_mask],
                    token_lengths_eval=tok_lens[neg_ctrl_mask],
                )
                neg_abst = float(np.mean(pred_neg["abstain"]))
                neg_fpr = float(np.mean(pred_neg["pred"] == 1))
            else:
                neg_abst, neg_fpr = float("nan"), float("nan")

            if clean_ai_mask.any():
                pred_ai = cp.predict(
                    probs_eval=p_for_h3[clean_ai_mask],
                    X_style_eval=style_cluster_feats[clean_ai_mask],
                    X_shift_eval=shift_feats[clean_ai_mask],
                    token_lengths_eval=tok_lens[clean_ai_mask],
                )
                clean_ai_tpr = float(np.mean(pred_ai["pred"] == 1))
                clean_ai_abstain = float(np.mean(pred_ai["abstain"]))
            else:
                clean_ai_tpr, clean_ai_abstain = float("nan"), float("nan")

            if typo_ai_mask.any():
                pred_typo = cp.predict(
                    probs_eval=p_for_h3[typo_ai_mask],
                    X_style_eval=style_cluster_feats[typo_ai_mask],
                    X_shift_eval=shift_feats[typo_ai_mask],
                    token_lengths_eval=tok_lens[typo_ai_mask],
                )
                typo_fn_by_variant[vname] = float(np.mean(pred_typo["pred"] != 1))

            guard_info["esl_unbounded_frac"] = float(pred_esl["unbounded_frac"])
            h3a_out[vname] = {
                "allowed_ood_eval": True,
                "esl_disparity": disp,
                "worst_esl_group": worst_esl_group,
                "worst_esl_fpr": float(worst_esl_fpr),
                "esl_abstain_rate": float(np.mean(pred_esl["abstain"])),
                "esl_unbounded_frac": float(pred_esl["unbounded_frac"]),
                "neg_ctrl_abstain_rate": neg_abst,
                "neg_ctrl_fpr": neg_fpr,
                "neg_ctrl_cohorts": neg_sub,
                "clean_ai_tpr": clean_ai_tpr,
                "clean_ai_abstain_rate": clean_ai_abstain,
                "p0_1_guard": guard_info,
                "summary": summary_cp,
            }

        # 95% cluster-bootstrap CIs for Native vs ESL (Raw) vs Human-Edited ESL cohorts
        esl_grp_sub = esl_group[m_esl]
        esl_ed_sub = edited[m_esl]
        esl_src_sub = src_all[m_esl]
        esl_y_sub = y_all[m_esl]
        is_native_sub = np.isin(esl_grp_sub, list(NATIVE_CTRL_GROUPS)) & (esl_y_sub == 0)
        is_edited_sub = (
            (~is_native_sub)
            & (esl_y_sub == 0)
            & ((esl_ed_sub == 1) | np.array([str(g).endswith("_edited") for g in esl_grp_sub], dtype=bool))
        )
        is_esl_raw_sub = (~is_native_sub) & (~is_edited_sub) & (esl_y_sub == 0)
        cohort_masks = {
            "native": is_native_sub,
            "esl_raw": is_esl_raw_sub,
            "esl_edited": is_edited_sub,
        }
        esl_cohort_fpr_ci: Dict[str, Dict[str, Any]] = {}
        method_fp_map: List[Tuple[str, np.ndarray, np.ndarray]] = [
            (
                "raw_ts",
                (p_tscale[m_esl] >= tau_cal).astype(np.float64),
                np.zeros(int(m_esl.sum()), dtype=bool),
            ),
            *[
                (vname, esl_pred_binary_by_variant[vname], esl_abstain_by_variant[vname])
                for vname, _ in CONFORMAL_ABLATIONS
                if vname in esl_pred_binary_by_variant
            ],
        ]
        for mkey, fp_vec, abst_vec in method_fp_map:
            m_cohorts: Dict[str, Any] = {}
            for cname_c, cmask_c in cohort_masks.items():
                if not cmask_c.any():
                    continue
                ci_c = _safe_cluster_ci(
                    lambda arr: float(np.mean(arr)),
                    (fp_vec[cmask_c],),
                    source_ids=esl_src_sub[cmask_c],
                    n_resamples=n_resamples,
                    seed=0,
                )
                m_cohorts[cname_c] = {
                    "n": int(cmask_c.sum()),
                    "point": ci_c.get("point"),
                    "lo": ci_c.get("lo"),
                    "hi": ci_c.get("hi"),
                    "abstain_rate": float(np.mean(abst_vec[cmask_c])),
                    "status": ci_c.get("status", "ok"),
                }
            esl_cohort_fpr_ci[mkey] = m_cohorts

        # Paired cluster-bootstrap tests on ESL-only human FP indicator:
        #   (1) SS-MCP vs Global Split, and
        #   (2) SS-MCP vs 1D Length-MCP (pre-registered P2-F4 comparator).
        esl_only_mask = (~np.isin(esl_group[m_esl], list(NATIVE_CTRL_GROUPS))) & (y_all[m_esl] == 0)
        h3a_paired_ss_vs_global = None
        h3a_paired_ss_vs_length = None
        if esl_only_mask.any():
            h3a_paired_ss_vs_global = _safe_paired_diff_ci(
                lambda fp_arr: float(np.mean(fp_arr)),
                (esl_pred_binary_by_variant["ss_mcp_h3a"][esl_only_mask],),
                (esl_pred_binary_by_variant["global_split"][esl_only_mask],),
                source_ids=src_all[m_esl][esl_only_mask],
                n_resamples=n_resamples,
                seed=0,
            )
            h3a_paired_ss_vs_length = _safe_paired_diff_ci(
                lambda fp_arr: float(np.mean(fp_arr)),
                (esl_pred_binary_by_variant["ss_mcp_h3a"][esl_only_mask],),
                (esl_pred_binary_by_variant["length_mcp_2505_05084"][esl_only_mask],),
                source_ids=src_all[m_esl][esl_only_mask],
                n_resamples=n_resamples,
                seed=0,
            )

        typo_extra_fn = (
            float(typo_fn_by_variant["ss_mcp_h3a"] - typo_fn_by_variant["global_split"])
            if ("ss_mcp_h3a" in typo_fn_by_variant and "global_split" in typo_fn_by_variant)
            else 0.0
        )

        h3_results["h3a_esl_fairness"] = {
            "allowed_ood_eval": True,
            "variants": h3a_out,
            "esl_cohort_fpr_ci": esl_cohort_fpr_ci,
            "paired_diff_ss_mcp_minus_global_esl_fpr": h3a_paired_ss_vs_global,
            "paired_diff_ss_mcp_minus_length_mcp_esl_fpr": h3a_paired_ss_vs_length,
            "typo_extra_fn": typo_extra_fn,
        }

    # --- H3b: Shift Coverage & AURC (alpha=0.10) across 100%, 30%-mixed, 10%-mixed streams ---
    idx_clean_ev = np.where(m_eval & (attacks == "none"))[0]
    idx_k1_ood = (
        np.where(m_etraj & (dose_k == 1) & np.isin(paraphraser, ["olmo2", "mistral"]))[0]
        if int((m_etraj & (dose_k == 1) & np.isin(paraphraser, ["olmo2", "mistral"])).sum()) > 0
        else np.where(m_eval & (attacks == "paraphrase"))[0]
    )
    if len(idx_clean_ev) > 0 and len(idx_k1_ood) > 0:
        mahal = p_sconf.MahalanobisOODGate().fit(shift_feats[m_cfit], y_all[m_cfit])
        mahal_tau_ood = float(mahal.calibrate_threshold(shift_feats[m_cconf], alpha=0.10))
        h3b_streams: Dict[str, Any] = {}
        for rate in (1.0, 0.30, 0.10):
            s_idx, actual_rate = _build_mixed_stream(idx_clean_ev, idx_k1_ood, contamination_rate=rate)
            mahal_conf = mahal.confidence(shift_feats[s_idx])
            mahal_aurc = float(p_met.aurc(y_all[s_idx], p_for_h3[s_idx], conf=mahal_conf, tau=tau_cal))
            mahal_abst = float(np.mean(mahal.predict_abstain(shift_feats[s_idx], threshold=mahal_tau_ood)))

            stream_out: Dict[str, Any] = {
                "target_contamination_rate": float(rate),
                "actual_contamination_rate": float(actual_rate),
                "n_stream": int(len(s_idx)),
                "mahalanobis_ood_aurc": mahal_aurc,
                "mahalanobis_abstain_rate": mahal_abst,
                "variants": {},
            }
            conf_by_variant: Dict[str, np.ndarray] = {}

            for vname, flags in CONFORMAL_ABLATIONS:
                cp, guard_info = _fit_sswcp_guarded(
                    use_style_mondrian=flags["use_style_mondrian"],
                    use_length_mcp=flags["use_length_mcp"],
                    use_density_weights=flags["use_density_weights"],
                    X_style_fit=style_cluster_feats[m_cfit],
                    y_fit=y_all[m_cfit],
                    X_shift_fit=shift_feats[m_cfit],
                    X_shift_unlabeled=shift_feats[s_idx],
                    tok_lens_fit=tok_lens[m_cfit],
                    k_candidates=STYLE_K_CANDIDATES,
                    min_stratum_size=min_stratum_size,
                    min_human_stratum_size=min_human_stratum_size,
                    w_max=10.0,
                    n_folds=5,
                    seed=0,
                )
                cp.calibrate(
                    probs_conf=p_for_h3[m_cconf],
                    y_conf=y_all[m_cconf],
                    X_style_conf=style_cluster_feats[m_cconf],
                    X_shift_conf=shift_feats[m_cconf],
                    token_lengths_conf=tok_lens[m_cconf],
                    alpha=0.10,
                )
                pr = cp.predict(
                    probs_eval=p_for_h3[s_idx],
                    X_style_eval=style_cluster_feats[s_idx],
                    X_shift_eval=shift_feats[s_idx],
                    token_lengths_eval=tok_lens[s_idx],
                )
                cov = float(p_conf.marginal_coverage(pr["sets"], y_all[s_idx]))
                abst = float(np.mean(pr["abstain"]))
                conf_score = _conformal_aurc_confidence(p_for_h3[s_idx], pr["abstain"])
                conf_by_variant[vname] = conf_score
                aurc_v = float(p_met.aurc(y_all[s_idx], p_for_h3[s_idx], conf=conf_score, tau=tau_cal))
                rel_aurc_vs_mahal = float((mahal_aurc - aurc_v) / max(mahal_aurc, 1e-12))

                stream_out["variants"][vname] = {
                    "coverage": cov,
                    "abstain_rate": abst,
                    "mean_set_size": float(p_conf.mean_set_size(pr["sets"])),
                    "aurc": aurc_v,
                    "rel_aurc_vs_mahalanobis": rel_aurc_vs_mahal,
                    "n_eff": float(pr["n_eff"]),
                    "n_eff_ratio": float(pr["n_eff_ratio"]),
                    "tv_bound": float(pr["tv_bound"]),
                    "unbounded_frac": float(pr["unbounded_frac"]),
                    "p0_1_guard": guard_info,
                    "structure": cp.to_json_summary(),
                }

            # Paired cluster-bootstrap diff: ss_wcp_full AURC vs Mahalanobis OOD AURC
            stream_out["paired_diff_ss_wcp_minus_mahal_aurc"] = _safe_paired_diff_ci(
                lambda yy, pp, cc: p_met.aurc(yy, pp, conf=cc, tau=tau_cal),
                (y_all[s_idx], p_for_h3[s_idx], conf_by_variant["ss_wcp_full"]),
                (y_all[s_idx], p_for_h3[s_idx], mahal_conf),
                source_ids=src_all[s_idx],
                n_resamples=n_resamples,
                seed=0,
            )
            h3b_streams[f"rate_{int(round(rate * 100))}pct"] = stream_out
        h3_results["h3b_shift_coverage"] = h3b_streams

    # --- Selective-Classification Risk-Coverage & FPR-vs-TPR Pareto Summary (Fig 3) ---
    defense_pareto: Dict[str, Any] = {"available": False}
    pareto_idx = idx_k1_ood if len(idx_k1_ood) > 0 else np.where(m_eval & (attacks == "paraphrase"))[0]
    if len(pareto_idx) > 0 and bool((y_all[pareto_idx] == 0).any() and (y_all[pareto_idx] == 1).any()):
        p_raw_all = p_cal.calibrated_proba(z_all, 1.0)
        tau_raw = float(p_met.threshold_at_fpr(y_all[m_cconf], p_raw_all[m_cconf], target_fpr=0.01))
        y_par = y_all[pareto_idx]

        rc_curves: Dict[str, Any] = {}
        op_points: Dict[str, Any] = {}

        for mkey, probs_full, tau_m in [
            ("raw", p_raw_all, tau_raw),
            ("ts", p_tscale, tau_cal),
        ]:
            rc_curves[mkey] = _risk_coverage_curve_points(y_par, probs_full[pareto_idx], tau=tau_m)
            ev_m = p_met.eval_at_fixed_threshold(y_par, probs_full[pareto_idx], tau=tau_m)
            op_points[mkey] = {
                "fpr": ev_m["fpr"],
                "tpr": ev_m["tpr"],
                "risk": ev_m["risk"],
                "abstain_rate": 0.0,
                "aurc": rc_curves[mkey]["aurc"],
            }

        if p_dqats is not None:
            tau_dq = float(p_met.threshold_at_fpr(y_all[m_cconf], p_dqats[m_cconf], target_fpr=0.01))
            rc_curves["dqats"] = _risk_coverage_curve_points(y_par, p_dqats[pareto_idx], tau=tau_dq)
            ev_dq = p_met.eval_at_fixed_threshold(y_par, p_dqats[pareto_idx], tau=tau_dq)
            op_points["dqats"] = {
                "fpr": ev_dq["fpr"],
                "tpr": ev_dq["tpr"],
                "risk": ev_dq["risk"],
                "abstain_rate": 0.0,
                "aurc": rc_curves["dqats"]["aurc"],
            }

        cp_par, _ = _fit_sswcp_guarded(
            use_style_mondrian=True,
            use_length_mcp=False,
            use_density_weights=True,
            X_style_fit=style_cluster_feats[m_cfit],
            y_fit=y_all[m_cfit],
            X_shift_fit=shift_feats[m_cfit],
            X_shift_unlabeled=shift_feats[pareto_idx],
            tok_lens_fit=tok_lens[m_cfit],
            k_candidates=STYLE_K_CANDIDATES,
            min_stratum_size=min_stratum_size,
            min_human_stratum_size=min_human_stratum_size,
            w_max=10.0,
            n_folds=5,
            seed=0,
        )
        cp_par.calibrate(
            probs_conf=p_for_h3[m_cconf],
            y_conf=y_all[m_cconf],
            X_style_conf=style_cluster_feats[m_cconf],
            X_shift_conf=shift_feats[m_cconf],
            token_lengths_conf=tok_lens[m_cconf],
            alpha=0.10,
            class_conditional_human_alpha=0.01,
        )
        pr_par = cp_par.predict(
            probs_eval=p_for_h3[pareto_idx],
            X_style_eval=style_cluster_feats[pareto_idx],
            X_shift_eval=shift_feats[pareto_idx],
            token_lengths_eval=tok_lens[pareto_idx],
        )
        conf_sswcp = _conformal_aurc_confidence(p_for_h3[pareto_idx], pr_par["abstain"])
        rc_curves["ss_wcp"] = _risk_coverage_curve_points(
            y_par, p_for_h3[pareto_idx], tau=tau_cal, conf=conf_sswcp
        )
        neg_par = y_par == 0
        pos_par = y_par == 1
        pred_ai_par = pr_par["pred"] == 1
        op_points["ss_wcp"] = {
            "fpr": float(np.mean(pred_ai_par[neg_par])),
            "tpr": float(np.mean(pred_ai_par[pos_par])),
            "risk": float(np.mean((pr_par["pred"] != y_par)[~pr_par["abstain"]]))
            if (~pr_par["abstain"]).any()
            else 0.0,
            "abstain_rate": float(np.mean(pr_par["abstain"])),
            "aurc": rc_curves["ss_wcp"]["aurc"],
        }

        mahal_par = p_sconf.MahalanobisOODGate().fit(shift_feats[m_cfit], y_all[m_cfit])
        mahal_conf_par = mahal_par.confidence(shift_feats[pareto_idx])
        rc_curves["mahalanobis_ood"] = _risk_coverage_curve_points(
            y_par, p_for_h3[pareto_idx], tau=tau_cal, conf=mahal_conf_par
        )

        defense_pareto = {
            "available": True,
            "n_eval": int(len(pareto_idx)),
            "risk_coverage_curves": rc_curves,
            "operating_points": op_points,
        }

    return {
        "run_id": run_id,
        "file": run["file"],
        "meta": meta,
        "sha256": run["sha256"],
        "barred_from_raid_ood_claims": barred_raid_ood,
        "allowed_ood_evals": (
            list(ALLOWED_OOD_EVALS_BARRED)
            if barred_raid_ood
            else ["raid_clean_ood", "raid_dipper_paraphrase", "raid_non_paraphrase_attacks", *ALLOWED_OOD_EVALS_BARRED]
        ),
        "global_temperature": T_global,
        "tau_cal_1pct": p_sconf.encode_tau_json(tau_cal),
        "h1_strata": h1_strata,
        "h1_para_vs_clean_ece_diff": h1_para_vs_clean,
        "unicode_norm_audit": unicode_audit,
        "h2_survival": h2_results,
        "h3_conformal": h3_results,
        "defense_pareto": defense_pareto,
    }


# ---------------------------------------------------------------------------
# H4 Optional Manifold Contraction Velocity Analysis
# ---------------------------------------------------------------------------

_H4_SHARD_RE = re.compile(r"^h4_velocity_s(\d+)of(\d+)\.npz$")
_RUN_SEED_RE = re.compile(r"^(?P<model_key>.+?)_(?P<regime>clean_fit|para_aug)_s(?P<seed>\d+)$")


def _resolve_h4_files(pred_dir: Path) -> Tuple[List[Path], Dict[str, Any]]:
    """Resolve monolithic or sharded ``h4_velocity*.npz`` files deterministically.

    Prefers monolithic ``h4_velocity.npz`` if present (preventing double-counting
    when stale shards sit beside a merged archive). Otherwise collects all
    ``h4_velocity_s<i>of<N>.npz`` shards sorted numerically by ``shard_idx``.
    """
    monolithic = pred_dir / "h4_velocity.npz"
    if monolithic.is_file():
        return [monolithic], {
            "is_sharded": False,
            "n_shards_found": 1,
            "expected_shards": 1,
            "shard_indices": [0],
            "shards_complete": True,
        }

    all_cands = sorted(pred_dir.glob("h4_velocity*.npz"))
    if not all_cands:
        return [], {
            "is_sharded": False,
            "n_shards_found": 0,
            "expected_shards": 0,
            "shard_indices": [],
            "shards_complete": False,
        }

    parsed: List[Tuple[int, int, Path]] = []
    other: List[Path] = []
    for p in all_cands:
        m = _H4_SHARD_RE.match(p.name)
        if m:
            parsed.append((int(m.group(2)), int(m.group(1)), p))
        else:
            other.append(p)

    if parsed:
        # Pick the shard set with the largest expected shard count (and sort numerically by shard_idx)
        target_num_shards = max(item[0] for item in parsed)
        chosen = sorted(
            [item for item in parsed if item[0] == target_num_shards],
            key=lambda item: (item[1], item[2].name),
        )
        shard_indices = [item[1] for item in chosen]
        files = [item[2] for item in chosen]
        complete = shard_indices == list(range(target_num_shards))
        return files, {
            "is_sharded": True,
            "n_shards_found": len(files),
            "expected_shards": int(target_num_shards),
            "shard_indices": shard_indices,
            "shards_complete": bool(complete),
        }

    return other, {
        "is_sharded": len(other) > 1,
        "n_shards_found": len(other),
        "expected_shards": len(other),
        "shard_indices": list(range(len(other))),
        "shards_complete": True,
    }


def analyze_h4_velocity(
    pred_dir: Path,
    n_resamples: int,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    # Check optional pilot report first (present even when pilot was killed)
    pilot_report: Optional[Dict[str, Any]] = None
    pilot_report_path: Optional[Path] = None
    search_dirs: List[Path] = [pred_dir, pred_dir.parent]
    if out_dir is not None and out_dir not in search_dirs:
        search_dirs.append(out_dir)
    for base_d in search_dirs:
        cand = base_d / "w6_pilot_report.json"
        if cand.is_file():
            pilot_report = json.loads(cand.read_text(encoding="utf-8"))
            pilot_report_path = cand
            break

    h4_files, shard_info = _resolve_h4_files(pred_dir)
    if not h4_files:
        out: Dict[str, Any] = {
            "available": False,
            "reason": "no h4_velocity*.npz present (pilot killed or not run)",
            "shard_info": shard_info,
        }
        if pilot_report is not None:
            out["pilot_auroc"] = float(pilot_report.get("auroc_gate_metric", float("nan")))
            out["pilot_verdict"] = p_report2.classify_h4_pilot_verdict(
                {"pilot_verdict": pilot_report.get("verdict"), "pilot_auroc": out["pilot_auroc"]}
            )
            out["pilot_report_file"] = pilot_report_path.name if pilot_report_path else None
        else:
            out["pilot_verdict"] = "NOT_RUN"
        return out

    parts = [load_npz_archive(p) for p in h4_files]
    vel_splits = np.concatenate([p["vel_splits"].astype(str) for p in parts])
    vel_strata = np.concatenate([p["vel_strata"].astype(str) for p in parts])
    y = np.concatenate([p["y_true"].astype(int) for p in parts])
    src = np.concatenate([p["source_ids"].astype(str) for p in parts])
    base_z = np.concatenate([p["base_logit"].astype(np.float64) for p in parts])
    v = np.concatenate([p["logit_velocity"].astype(np.float64) for p in parts])
    s2 = np.concatenate([p["traj_variance"].astype(np.float64) for p in parts])
    dppl = np.concatenate([p["delta_ppl"].astype(np.float64) for p in parts])

    # Deduplicate by doc_ids deterministically if overlapping shards were concatenated
    n_duplicates_dropped = 0
    if all("doc_ids" in p for p in parts):
        doc_ids_all = np.concatenate([p["doc_ids"].astype(str) for p in parts])
        seen: set[str] = set()
        keep_idx: List[int] = []
        for idx_row, did in enumerate(doc_ids_all.tolist()):
            if did not in seen:
                seen.add(did)
                keep_idx.append(idx_row)
        if len(keep_idx) < len(doc_ids_all):
            n_duplicates_dropped = int(len(doc_ids_all) - len(keep_idx))
            karr = np.asarray(keep_idx, dtype=int)
            vel_splits = vel_splits[karr]
            vel_strata = vel_strata[karr]
            y = y[karr]
            src = src[karr]
            base_z = base_z[karr]
            v = v[karr]
            s2 = s2[karr]
            dppl = dppl[karr]

    m_cal = vel_splits == "calib_vel"
    m_ev = vel_splits == "eval_vel"
    if not m_cal.any() or not m_ev.any():
        return {"available": False, "reason": "missing calib_vel or eval_vel rows"}

    # Fit static baseline vs velocity-augmented D-QATS strictly on calib_vel -> eval_vel
    t_base = p_cal.fit_temperature(base_z[m_cal], y[m_cal])
    p_base = p_cal.calibrated_proba(base_z, float(t_base["temperature"]))
    vel_feats = np.column_stack([v, s2, dppl])
    dq_vel = p_cals.fit_dqats(base_z[m_cal], y[m_cal], vel_feats[m_cal], dose_targets=None)
    p_vel = p_cals.apply_dqats(base_z, vel_feats, dq_vel)

    tau_base = float(p_met.threshold_at_fpr(y[m_cal], p_base[m_cal], 0.01))
    tau_vel = float(p_met.threshold_at_fpr(y[m_cal], p_vel[m_cal], 0.01))

    m_esl = m_ev & (vel_strata == "eval_esl")
    m_para = m_ev & (vel_strata == "eval_paraphrase")
    esl_fpr_base = float(np.mean(p_base[m_esl] >= tau_base)) if m_esl.any() else float("nan")
    esl_fpr_vel = float(np.mean(p_vel[m_esl] >= tau_vel)) if m_esl.any() else float("nan")
    para_ece_base = (
        float(p_met.expected_calibration_error(y[m_para], p_base[m_para], n_bins=15, debias=True))
        if m_para.any()
        else float("nan")
    )
    para_ece_vel = (
        float(p_met.expected_calibration_error(y[m_para], p_vel[m_para], n_bins=15, debias=True))
        if m_para.any()
        else float("nan")
    )

    rel_esl_red = (
        float((esl_fpr_base - esl_fpr_vel) / max(esl_fpr_base, 1e-12))
        if (np.isfinite(esl_fpr_base) and np.isfinite(esl_fpr_vel) and esl_fpr_base > 0.0)
        else 0.0
    )
    abs_k2_gain = (
        float(para_ece_base - para_ece_vel)
        if (np.isfinite(para_ece_base) and np.isfinite(para_ece_vel))
        else 0.0
    )
    rel_k2_red = (
        float(abs_k2_gain / max(para_ece_base, 1e-12))
        if (np.isfinite(para_ece_base) and para_ece_base > 0.0)
        else 0.0
    )

    # Compute pilot AUROC from report if available, else directly on eval_vel ESL vs AI/paraphrase
    if pilot_report is not None and "auroc_gate_metric" in pilot_report:
        pilot_auroc = float(pilot_report["auroc_gate_metric"])
    else:
        m_ai_p = m_ev & (y == 1) & np.isin(vel_strata, ["eval_paraphrase", "eval_clean_raid"])
        if m_esl.any() and m_ai_p.any():
            y_pil = np.concatenate([np.zeros(int(m_esl.sum()), dtype=int), np.ones(int(m_ai_p.sum()), dtype=int)])
            v_pil = np.concatenate([v[m_esl], v[m_ai_p]])
            d_pil = np.concatenate([dppl[m_esl], dppl[m_ai_p]])
            pilot_auroc = float(
                max(
                    p_met.auroc(y_pil, v_pil),
                    p_met.auroc(y_pil, -v_pil),
                    p_met.auroc(y_pil, d_pil),
                    p_met.auroc(y_pil, -d_pil),
                )
            )
        else:
            pilot_auroc = float("nan")

    paired_para_ece = (
        _safe_paired_diff_ci(
            lambda yy, pp: p_met.expected_calibration_error(yy, pp, n_bins=15, debias=True),
            (y[m_para], p_vel[m_para]),
            (y[m_para], p_base[m_para]),
            source_ids=src[m_para],
            n_resamples=n_resamples,
            seed=0,
        )
        if m_para.any()
        else None
    )

    pilot_verdict = p_report2.classify_h4_pilot_verdict(
        {
            "pilot_verdict": pilot_report.get("verdict") if pilot_report is not None else None,
            "pilot_auroc": pilot_auroc,
            "available": True,
        }
    )

    return {
        "available": True,
        "files": [p.name for p in h4_files],
        "shard_info": {**shard_info, "n_duplicates_dropped": int(n_duplicates_dropped)},
        "n_calib_vel": int(m_cal.sum()),
        "n_eval_vel": int(m_ev.sum()),
        "pilot_auroc": pilot_auroc,
        "pilot_verdict": pilot_verdict,
        "pilot_report_file": pilot_report_path.name if pilot_report_path else None,
        "esl_fpr_base": esl_fpr_base,
        "esl_fpr_vel": esl_fpr_vel,
        "rel_esl_fpr_reduction": rel_esl_red,
        "para_ece_base": para_ece_base,
        "para_ece_vel": para_ece_vel,
        "rel_k2_ece_reduction": rel_k2_red,
        "abs_k2_ece_gain": abs_k2_gain,
        "paired_diff_vel_minus_base_para_ece": paired_para_ece,
    }


# ---------------------------------------------------------------------------
# Phase 2 Falsification Gates (P2-F1 .. P2-F7) + Holm-Bonferroni FWER
# ---------------------------------------------------------------------------

def _to_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _run_git_readonly(args: Sequence[str], cwd: Path) -> Optional[subprocess.CompletedProcess[str]]:
    try:
        return subprocess.run(
            ["git", "-c", "core.quotePath=false", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None


def _parse_porcelain_paths(stdout: str) -> List[str]:
    paths: List[str] = []
    for line in stdout.splitlines():
        if len(line) < 4:
            continue
        entry = line[3:].strip()
        if " -> " in entry:
            for side in entry.split(" -> "):
                if side.strip():
                    paths.append(side.strip())
        elif entry:
            paths.append(entry)
    return paths


def check_engineering_gate(
    repo_root: Optional[Path] = None,
    *,
    pytest_returncode: Optional[int] = None,
    phase1_base_ref: Optional[str] = None,
    storage_limit_bytes: int = PHASE2_STORAGE_LIMIT_BYTES,
) -> Dict[str, Any]:
    """Fail-closed verification for Gate P2-F7 (pure NumPy, frozen Phase 1, pytest, storage)."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT

    # 1. Pure-NumPy AST import guard on src/parsec/ (fail closed if missing/empty/unparseable)
    src_parsec = root / "src" / "parsec"
    violations: List[str] = []
    if not src_parsec.is_dir():
        pure_numpy_core = False
        pure_numpy_core_status = "unverifiable: src/parsec directory not found"
    else:
        py_files = sorted(src_parsec.rglob("*.py"))
        if not py_files:
            pure_numpy_core = False
            pure_numpy_core_status = "unverifiable: no python modules found under src/parsec"
        else:
            allowed_roots = set(sys.stdlib_module_names) | {"numpy", "parsec"}
            for pyf in py_files:
                try:
                    tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
                except (OSError, SyntaxError, UnicodeDecodeError) as exc:
                    violations.append(f"{pyf.name}:parse_error:{exc}")
                    continue
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            if top not in allowed_roots:
                                violations.append(f"{pyf.name}:top_level:{alias.name}")
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        if top not in allowed_roots:
                            violations.append(f"{pyf.name}:top_level:{node.module}")
                forbidden = (
                    _FORBIDDEN_CORE_IMPORTS | {"matplotlib"}
                    if pyf.name in _PHASE2_STRICT_NO_MPL_FILES
                    else _FORBIDDEN_CORE_IMPORTS
                )
                allowed = allowed_roots | _ALLOWED_CORE_LAZY_EXTRAS.get(pyf.name, set())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            if top in forbidden or top not in allowed:
                                violations.append(f"{pyf.name}:{alias.name}")
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        if top in forbidden or top not in allowed:
                            violations.append(f"{pyf.name}:{node.module}")
            violations = sorted(set(violations))
            pure_numpy_core = len(violations) == 0
            pure_numpy_core_status = "ok" if pure_numpy_core else "forbidden_imports_found"

    # Shared git work-tree check (fail closed when unverifiable)
    wt_proc = _run_git_readonly(["rev-parse", "--is-inside-work-tree"], cwd=root)
    in_git_worktree = bool(
        wt_proc is not None and wt_proc.returncode == 0 and wt_proc.stdout.strip().lower() == "true"
    )

    # 2. Frozen Phase 1 preservation (branch committed diff + staged/unstaged + untracked; fail closed)
    phase1_frozen_clean = False
    dirty_frozen: List[str] = []
    resolved_base_ref: Optional[str] = None
    phase1_check_status = "unverifiable: not a git work tree"
    if in_git_worktree:
        if phase1_base_ref is not None:
            ref_proc = _run_git_readonly(["rev-parse", "--verify", "--quiet", str(phase1_base_ref)], cwd=root)
            if ref_proc is not None and ref_proc.returncode == 0:
                resolved_base_ref = str(phase1_base_ref)
            else:
                phase1_check_status = f"unverifiable: base ref {phase1_base_ref!r} not found"
        else:
            for cand_ref in ("origin/main", "main"):
                ref_proc = _run_git_readonly(["rev-parse", "--verify", "--quiet", cand_ref], cwd=root)
                if ref_proc is not None and ref_proc.returncode == 0:
                    resolved_base_ref = cand_ref
                    break
            if resolved_base_ref is None:
                phase1_check_status = "unverifiable: neither origin/main nor main ref found"

        if resolved_base_ref is not None:
            branch_proc = _run_git_readonly(
                ["diff", "--name-only", f"{resolved_base_ref}...HEAD", "--", *_FROZEN_P1_FILES],
                cwd=root,
            )
            wt_diff_proc = _run_git_readonly(
                ["diff", "--name-only", "HEAD", "--", *_FROZEN_P1_FILES],
                cwd=root,
            )
            status_proc = _run_git_readonly(
                ["status", "--porcelain=v1", "--", *_FROZEN_P1_FILES],
                cwd=root,
            )
            if (
                branch_proc is None
                or wt_diff_proc is None
                or status_proc is None
                or branch_proc.returncode != 0
                or wt_diff_proc.returncode != 0
                or status_proc.returncode != 0
            ):
                phase1_frozen_clean = False
                phase1_check_status = "unverifiable: git diff or status failed"
            else:
                dirty_set = {
                    line.strip()
                    for proc in (branch_proc, wt_diff_proc)
                    for line in proc.stdout.splitlines()
                    if line.strip()
                }
                dirty_set.update(_parse_porcelain_paths(status_proc.stdout))
                dirty_frozen = sorted(dirty_set)
                phase1_frozen_clean = len(dirty_frozen) == 0
                phase1_check_status = "ok" if phase1_frozen_clean else "dirty_frozen_files"

    # 3. Pytest verification (never hardcoded true; fails closed unless verified exit code 0 is supplied)
    if pytest_returncode is None:
        pytest_verified = False
        pytest_passed = False
        pytest_rc_out: Optional[int] = None
        pytest_status = "unverified"
    elif isinstance(pytest_returncode, bool) or not isinstance(pytest_returncode, (int, np.integer)):
        pytest_verified = False
        pytest_passed = False
        pytest_rc_out = None
        pytest_status = "unverifiable: invalid pytest_returncode"
    else:
        pytest_verified = True
        pytest_rc_out = int(pytest_returncode)
        pytest_passed = pytest_rc_out == 0
        pytest_status = "passed" if pytest_passed else f"failed_exit_{pytest_rc_out}"

    # 4. Storage hygiene: heavy dirs git-ignored, no forbidden weights tracked, results/phase2/ < 50 MB
    storage_hygiene_ok = False
    storage_hygiene_status = "unverifiable: not a git work tree"
    tracked_bytes: Optional[int] = None
    tracked_mb: Optional[float] = None
    tracked_files_count: Optional[int] = None
    unignored_required_dirs: List[str] = []
    tracked_forbidden_storage_files: List[str] = []
    limit_bytes = int(storage_limit_bytes)

    if limit_bytes <= 0:
        storage_hygiene_status = "unverifiable: storage_limit_bytes must be positive"
    elif in_git_worktree:
        ignore_check_failed = False
        for req_dir in _REQUIRED_IGNORED_P2_DIRS:
            ig_proc = _run_git_readonly(["check-ignore", "-q", f"{req_dir}/.probe"], cwd=root)
            if ig_proc is None or ig_proc.returncode not in (0, 1):
                ignore_check_failed = True
                storage_hygiene_status = f"unverifiable: git check-ignore failed for {req_dir}"
                break
            if ig_proc.returncode == 1:
                unignored_required_dirs.append(req_dir)

        if not ignore_check_failed:
            ls_proc = _run_git_readonly(
                ["ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "results/phase2"],
                cwd=root,
            )
            if ls_proc is None or ls_proc.returncode != 0:
                storage_hygiene_status = "unverifiable: git ls-files failed for results/phase2"
            else:
                rel_files = sorted({p for p in ls_proc.stdout.split("\0") if p})
                total = 0
                stat_failed_path: Optional[str] = None
                for rel in rel_files:
                    rel_lower = rel.lower()
                    in_heavy_dir = any(
                        rel == d or rel.startswith(d + "/") for d in _REQUIRED_IGNORED_P2_DIRS
                    )
                    has_bad_suffix = rel_lower.endswith(_FORBIDDEN_WEIGHT_SUFFIXES)
                    if in_heavy_dir or has_bad_suffix:
                        tracked_forbidden_storage_files.append(rel)
                    full_p = root / rel
                    try:
                        if not full_p.is_file():
                            stat_failed_path = rel
                            break
                        total += int(full_p.stat().st_size)
                    except OSError:
                        stat_failed_path = rel
                        break

                if stat_failed_path is not None:
                    storage_hygiene_status = f"unverifiable: cannot stat {stat_failed_path}"
                else:
                    tracked_bytes = int(total)
                    tracked_mb = total / 1_000_000
                    tracked_files_count = int(len(rel_files))
                    reasons: List[str] = []
                    if unignored_required_dirs:
                        reasons.append("unignored_required_dirs")
                    if tracked_forbidden_storage_files:
                        reasons.append("tracked_forbidden_files")
                    if tracked_bytes >= limit_bytes:
                        reasons.append("exceeds_storage_limit")
                    storage_hygiene_ok = len(reasons) == 0
                    storage_hygiene_status = "ok" if storage_hygiene_ok else ",".join(reasons)

    return {
        "phase1_frozen_clean": phase1_frozen_clean,
        "dirty_frozen_files": dirty_frozen,
        "phase1_base_ref": resolved_base_ref,
        "phase1_check_status": phase1_check_status,
        "pure_numpy_core": pure_numpy_core,
        "pure_numpy_core_status": pure_numpy_core_status,
        "forbidden_import_violations": violations,
        "pytest_passed": pytest_passed,
        "pytest_verified": pytest_verified,
        "pytest_returncode": pytest_rc_out,
        "pytest_status": pytest_status,
        "storage_hygiene_ok": storage_hygiene_ok,
        "storage_hygiene_status": storage_hygiene_status,
        "tracked_results_phase2_bytes": tracked_bytes,
        "tracked_results_phase2_mb": tracked_mb,
        "tracked_results_phase2_files": tracked_files_count,
        "storage_limit_bytes": limit_bytes,
        "unignored_required_dirs": unignored_required_dirs,
        "tracked_forbidden_storage_files": tracked_forbidden_storage_files,
    }


def _check_engineering_gate(
    repo_root: Optional[Path] = None,
    *,
    pytest_returncode: Optional[int] = None,
    phase1_base_ref: Optional[str] = None,
    storage_limit_bytes: int = PHASE2_STORAGE_LIMIT_BYTES,
) -> Dict[str, Any]:
    """Backwards-compatible internal wrapper for :func:`check_engineering_gate`."""
    return check_engineering_gate(
        repo_root=repo_root,
        pytest_returncode=pytest_returncode,
        phase1_base_ref=phase1_base_ref,
        storage_limit_bytes=storage_limit_bytes,
    )


def compute_esl_vs_native_gap(variant: Dict[str, Any]) -> Dict[str, Any]:
    """Compute unclipped worst-group ESL-vs-Native FPR disparity from an H3a variant summary."""
    disp = variant.get("esl_disparity") or {}
    worst_esl = _to_finite_float(variant.get("worst_esl_fpr"))
    ref_fpr = _to_finite_float(disp.get("ref_fpr"))
    ref_gap_clipped = _to_finite_float(disp.get("ref_gap"))

    if worst_esl is not None and ref_fpr is not None:
        signed_gap = float(worst_esl - ref_fpr)
        return {
            "worst_esl_fpr": worst_esl,
            "ref_fpr": ref_fpr,
            "ref_gap_clipped": ref_gap_clipped,
            "signed_gap": signed_gap,
            "abs_gap": float(abs(signed_gap)),
            "positive_gap": float(max(0.0, signed_gap)),
            "gap_source": "worst_esl_minus_ref",
        }

    # A max-min spread cannot identify the native reference or the sign.
    return {
        "worst_esl_fpr": worst_esl,
        "ref_fpr": ref_fpr,
        "ref_gap_clipped": ref_gap_clipped,
        "signed_gap": None,
        "abs_gap": None,
        "positive_gap": None,
        "gap_source": "unavailable",
    }


def compute_p2_f4_gate_input(
    primary_run: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """Compute P2-F4 gate evidence and raw p-value from a primary run's H3a summary.

    Uses unclipped ESL-vs-Native FPR disparity (``worst_esl_fpr - ref_fpr``) and requires
    ``SS-MCP`` to strictly reduce BOTH disparity magnitude (``abs_gap``) AND absolute
    ``worst_esl_fpr`` relative to 1D ``length_mcp_2505_05084`` (no ties, no clipped-zero
    collapse, and no leveling-down win via inflated native FPR).
    """
    if not isinstance(primary_run, dict):
        return None, None
    h3a = (primary_run.get("h3_conformal") or {}).get("h3a_esl_fairness")
    if not isinstance(h3a, dict):
        return None, None
    variants = h3a.get("variants") or {}
    if not all(k in variants for k in ("global_split", "length_mcp_2505_05084", "ss_mcp_h3a")):
        return None, None

    g_var = variants["global_split"]
    l_var = variants["length_mcp_2505_05084"]
    s_var = variants["ss_mcp_h3a"]

    g_gap = compute_esl_vs_native_gap(g_var)
    l_gap = compute_esl_vs_native_gap(l_var)
    s_gap = compute_esl_vs_native_gap(s_var)

    g_signed = g_gap["signed_gap"]
    g_abs = g_gap["abs_gap"]
    s_abs = s_gap["abs_gap"]
    l_abs = l_gap["abs_gap"]
    s_worst_esl = s_gap["worst_esl_fpr"]
    l_worst_esl = l_gap["worst_esl_fpr"]

    if g_signed is not None and g_signed > 0.0 and g_abs is not None and s_abs is not None:
        rel_gap_red = float((g_abs - s_abs) / max(g_abs, 1e-12))
    else:
        rel_gap_red = 0.0

    beats_length_mcp = bool(
        s_abs is not None
        and l_abs is not None
        and s_worst_esl is not None
        and l_worst_esl is not None
        and (s_abs < l_abs)
        and (s_worst_esl < l_worst_esl)
    )

    g_ai_tpr = _to_finite_float(g_var.get("clean_ai_tpr"))
    s_ai_tpr = _to_finite_float(s_var.get("clean_ai_tpr"))
    ai_tpr_loss = float(g_ai_tpr - s_ai_tpr) if (g_ai_tpr is not None and s_ai_tpr is not None) else 0.0

    s_ai_abst = _to_finite_float(s_var.get("clean_ai_abstain_rate"))
    pv_vs_length = _to_finite_float(
        (h3a.get("paired_diff_ss_mcp_minus_length_mcp_esl_fpr") or {}).get("p_two_sided")
    )
    pv_vs_global = _to_finite_float(
        (h3a.get("paired_diff_ss_mcp_minus_global_esl_fpr") or {}).get("p_two_sided")
    )
    if pv_vs_length is not None:
        pv_f4 = pv_vs_length
        p_comparator: Optional[str] = "length_mcp_2505_05084"
    elif pv_vs_global is not None:
        pv_f4 = pv_vs_global
        p_comparator = "global_split"
    else:
        pv_f4 = None
        p_comparator = None

    gate_input = {
        "primary_run": primary_run["run_id"],
        "rel_gap_reduction": rel_gap_red,
        "beats_length_mcp": beats_length_mcp,
        "p_comparator": p_comparator,
        "worst_esl_fpr": float(s_worst_esl) if s_worst_esl is not None else float("nan"),
        "length_mcp_worst_esl_fpr": l_worst_esl,
        "global_esl_vs_native_gap_signed": g_signed,
        "length_mcp_esl_vs_native_gap_signed": l_gap["signed_gap"],
        "ss_mcp_esl_vs_native_gap_signed": s_gap["signed_gap"],
        "length_mcp_esl_vs_native_gap_abs": l_abs,
        "ss_mcp_esl_vs_native_gap_abs": s_abs,
        "clean_ai_tpr_loss": max(0.0, ai_tpr_loss),
        "neg_ctrl_abstention": float(s_var["neg_ctrl_abstain_rate"]),
        "neg_ctrl_fpr": float(s_var["neg_ctrl_fpr"]),
        "ai_abstention_in_esl_strata": float(s_ai_abst) if s_ai_abst is not None else 0.0,
        "typo_extra_fn": float(h3a.get("typo_extra_fn", 0.0)),
        "p_key": "P2-F4",
    }
    return gate_input, pv_f4


def recompute_affected_gate_verdicts(
    summary_or_path: Union[Dict[str, Any], Path, str],
    *,
    repo_root: Optional[Path] = None,
    pytest_returncode: Optional[int] = None,
    phase1_base_ref: Optional[str] = None,
    storage_limit_bytes: int = PHASE2_STORAGE_LIMIT_BYTES,
) -> Dict[str, Any]:
    """Independently recompute affected P2-F4 and P2-F7 gate inputs/verdicts from archived summary.

    Read-only: never modifies archived files or mutates the caller's summary dict.
    """
    if isinstance(summary_or_path, (str, Path)):
        summary = json.loads(Path(summary_or_path).read_text(encoding="utf-8"))
    elif isinstance(summary_or_path, dict):
        summary = summary_or_path
    else:
        raise TypeError(f"summary_or_path must be a dict, str, or Path, got {type(summary_or_path)!r}")

    runs = summary.get("runs") or {}
    archived_f4_run_id = ((summary.get("gates") or {}).get("P2-F4") or {}).get("evidence", {}).get("primary_run")
    primary_mbert: Optional[Dict[str, Any]] = None
    if isinstance(archived_f4_run_id, str) and archived_f4_run_id in runs:
        primary_mbert = runs[archived_f4_run_id]
    if primary_mbert is None:
        primary_mbert = _select_primary_run(runs, "mbert_large")
    if primary_mbert is None:
        non_barred = [
            r for _, r in sorted(runs.items()) if not r.get("barred_from_raid_ood_claims", False)
        ]
        if non_barred:
            primary_mbert = non_barred[0]

    holm_cfg = (summary.get("holm_bonferroni") or {}).get("gate_family") or {}
    alpha_fwer = _to_finite_float(
        holm_cfg.get("alpha", (summary.get("config") or {}).get("alpha_fwer", 0.05))
    )
    if alpha_fwer is None:
        alpha_fwer = 0.05

    gate_pvals: Dict[str, float] = {}
    for k, v in (holm_cfg.get("raw_p") or {}).items():
        fv = _to_finite_float(v)
        if fv is not None:
            gate_pvals[str(k)] = fv

    gate_inputs: Dict[str, Any] = {}
    f4_input, pv_f4 = compute_p2_f4_gate_input(primary_mbert)
    if f4_input is not None:
        gate_inputs["P2-F4"] = f4_input
        if pv_f4 is not None:
            gate_pvals["P2-F4"] = pv_f4

    f7_input = check_engineering_gate(
        repo_root=repo_root,
        pytest_returncode=pytest_returncode,
        phase1_base_ref=phase1_base_ref,
        storage_limit_bytes=storage_limit_bytes,
    )
    gate_inputs["P2-F7"] = f7_input
    gate_inputs["p_values"] = gate_pvals

    all_gates, holm_gates = p_report2.evaluate_phase2_gates([], gate_inputs=gate_inputs, holm_alpha=alpha_fwer)
    affected_gates = ["P2-F4", "P2-F7"]
    affected_keys = {
        "P2-F4": [
            "gates.P2-F4.status",
            "gates.P2-F4.reason",
            "gates.P2-F4.evidence.beats_length_mcp",
            "gates.P2-F4.evidence.p_comparator",
            "gates.P2-F4.evidence.rel_gap_reduction",
            "gates.P2-F4.evidence.global_esl_vs_native_gap_signed",
            "gates.P2-F4.evidence.length_mcp_esl_vs_native_gap_signed",
            "gates.P2-F4.evidence.ss_mcp_esl_vs_native_gap_signed",
            "gates.P2-F4.evidence.length_mcp_esl_vs_native_gap_abs",
            "gates.P2-F4.evidence.ss_mcp_esl_vs_native_gap_abs",
            "gates.P2-F4.evidence.length_mcp_worst_esl_fpr",
        ],
        "P2-F7": [
            "gates.P2-F7.status",
            "gates.P2-F7.reason",
            "gates.P2-F7.evidence.phase1_frozen_clean",
            "gates.P2-F7.evidence.dirty_frozen_files",
            "gates.P2-F7.evidence.phase1_base_ref",
            "gates.P2-F7.evidence.phase1_check_status",
            "gates.P2-F7.evidence.pure_numpy_core",
            "gates.P2-F7.evidence.pure_numpy_core_status",
            "gates.P2-F7.evidence.forbidden_import_violations",
            "gates.P2-F7.evidence.pytest_passed",
            "gates.P2-F7.evidence.pytest_verified",
            "gates.P2-F7.evidence.pytest_returncode",
            "gates.P2-F7.evidence.pytest_status",
            "gates.P2-F7.evidence.storage_hygiene_ok",
            "gates.P2-F7.evidence.storage_hygiene_status",
            "gates.P2-F7.evidence.tracked_results_phase2_bytes",
            "gates.P2-F7.evidence.tracked_results_phase2_mb",
            "gates.P2-F7.evidence.tracked_results_phase2_files",
            "gates.P2-F7.evidence.storage_limit_bytes",
            "gates.P2-F7.evidence.unignored_required_dirs",
            "gates.P2-F7.evidence.tracked_forbidden_storage_files",
        ],
    }
    return _json_clean(
        {
            "affected_gates": affected_gates,
            "affected_keys": affected_keys,
            "gate_inputs": {g: gate_inputs.get(g) for g in affected_gates},
            "gates": {g: all_gates[g] for g in affected_gates},
            "holm_gate_family": holm_gates,
        }
    )


def _select_primary_run(runs_out: Dict[str, Any], prefix: str) -> Optional[Dict[str, Any]]:
    """Select canonical non-barred clean_fit run matching prefix (prefers seed 42 / sorted)."""
    cands = [
        (rid, r)
        for rid, r in sorted(runs_out.items())
        if (not r.get("barred_from_raid_ood_claims", False)) and rid.startswith(prefix)
    ]
    if not cands:
        return None
    clean_cands = [
        (rid, r) for rid, r in cands if str(r.get("meta", {}).get("regime", "")) == "clean_fit" or "clean_fit" in rid
    ]
    pool = clean_cands or cands
    for rid, r in pool:
        if rid.endswith("_s42") or r.get("meta", {}).get("seed") == 42:
            return r
    return pool[0][1]


def build_gates_and_holm(
    runs_out: Dict[str, Any],
    h4_out: Dict[str, Any],
    alpha_fwer: float = 0.05,
    *,
    repo_root: Optional[Path] = None,
    pytest_returncode: Optional[int] = None,
    phase1_base_ref: Optional[str] = None,
    storage_limit_bytes: int = PHASE2_STORAGE_LIMIT_BYTES,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Assemble gate_inputs for P2-F1..P2-F7 and apply Holm-Bonferroni FWER."""
    non_barred = {
        rid: r for rid, r in sorted(runs_out.items()) if not r.get("barred_from_raid_ood_claims", False)
    }

    primary_mbert = _select_primary_run(runs_out, "mbert_large")
    if primary_mbert is None and non_barred:
        primary_mbert = next(iter(non_barred.values()))
    primary_kev = _select_primary_run(runs_out, "kev_fitted")

    gate_pvals: Dict[str, float] = {}
    all_confirmatory_pvals: Dict[str, float] = {}
    gate_inputs: Dict[str, Any] = {}

    # Collect per-run confirmatory paired cluster-bootstrap p-values
    for rid, r in sorted(runs_out.items()):
        h2 = r.get("h2_survival", {})
        if h2.get("available"):
            for tag, key in [
                (f"{rid}:dqats_vs_tscale_ece", "paired_diff_dqats_minus_tscale_ece"),
                (f"{rid}:dqats_vs_tscale_brier", "paired_diff_dqats_minus_tscale_brier"),
                (f"{rid}:dqats_vs_sqats_ece", "paired_diff_dqats_minus_sqats_ece"),
            ]:
                pv = (h2.get(key) or {}).get("p_two_sided")
                if isinstance(pv, (int, float)) and np.isfinite(pv):
                    all_confirmatory_pvals[tag] = float(pv)

        h3a = r.get("h3_conformal", {}).get("h3a_esl_fairness")
        if h3a:
            pv = (h3a.get("paired_diff_ss_mcp_minus_global_esl_fpr") or {}).get("p_two_sided")
            if isinstance(pv, (int, float)) and np.isfinite(pv):
                all_confirmatory_pvals[f"{rid}:ss_mcp_vs_global_esl_fpr"] = float(pv)

        h3b = r.get("h3_conformal", {}).get("h3b_shift_coverage", {})
        if "rate_100pct" in h3b:
            pv = (h3b["rate_100pct"].get("paired_diff_ss_wcp_minus_mahal_aurc") or {}).get("p_two_sided")
            if isinstance(pv, (int, float)) and np.isfinite(pv):
                all_confirmatory_pvals[f"{rid}:ss_wcp_vs_mahal_aurc_100pct"] = float(pv)

        if not r.get("barred_from_raid_ood_claims", False):
            pv_p1 = (r.get("h1_para_vs_clean_ece_diff") or {}).get("p_two_sided")
            if isinstance(pv_p1, (int, float)) and np.isfinite(pv_p1):
                all_confirmatory_pvals[f"{rid}:dipper_vs_clean_ece"] = float(pv_p1)

    # --- P2-F1: H1a Scale Replication (STRICTLY non-barred RAID runs) ---
    clean_eces = [
        float(r["h1_strata"]["eval_clean_id"]["ece_db"])
        for r in non_barred.values()
        if "eval_clean_id" in r.get("h1_strata", {})
        and np.isfinite(r["h1_strata"]["eval_clean_id"]["ece_db"])
    ]
    if (
        primary_mbert is not None
        and clean_eces
        and "eval_dipper_paraphrase" in primary_mbert.get("h1_strata", {})
        and "eval_clean_id" in primary_mbert.get("h1_strata", {})
    ):
        st_m = primary_mbert["h1_strata"]
        pv_f1 = (primary_mbert.get("h1_para_vs_clean_ece_diff") or {}).get("p_two_sided")
        if isinstance(pv_f1, (int, float)) and np.isfinite(pv_f1):
            gate_pvals["P2-F1"] = float(pv_f1)
        gate_inputs["P2-F1"] = {
            "primary_run": primary_mbert["run_id"],
            "clean_best_ece_db": float(min(clean_eces)),
            "mbert_para_ece_db": float(st_m["eval_dipper_paraphrase"]["ece_db"]),
            "mbert_para_risk_1pct": float(st_m["eval_dipper_paraphrase"]["transferred_1pct"]["risk"]),
            "mbert_clean_risk_1pct": float(st_m["eval_clean_id"]["transferred_1pct"]["risk"]),
            "p_key": "P2-F1",
        }

    # --- P2-F2: H1b Authentic kev_fitted ---
    if (
        primary_kev is not None
        and primary_mbert is not None
        and "eval_clean_id" in primary_kev.get("h1_strata", {})
        and "eval_clean_ood" in primary_kev.get("h1_strata", {})
        and "eval_clean_ood" in primary_mbert.get("h1_strata", {})
    ):
        st_k = primary_kev["h1_strata"]
        st_m = primary_mbert["h1_strata"]
        gate_inputs["P2-F2"] = {
            "kev_run": primary_kev["run_id"],
            "mbert_run": primary_mbert["run_id"],
            "kev_clean_auroc": float(st_k["eval_clean_id"]["auroc"]),
            "kev_clean_ece_db": float(st_k["eval_clean_id"]["ece_db"]),
            "kev_ood_tpr_1pct": float(st_k["eval_clean_ood"]["transferred_1pct"]["tpr"]),
            "mbert_ood_tpr_1pct": float(st_m["eval_clean_ood"]["transferred_1pct"]["tpr"]),
        }

    # --- P2-F3: H2 D-QATS ---
    if primary_mbert is not None and primary_mbert.get("h2_survival", {}).get("available"):
        h2 = primary_mbert["h2_survival"]
        pv_f3 = (h2.get("paired_diff_dqats_minus_tscale_ece") or {}).get("p_two_sided")
        if isinstance(pv_f3, (int, float)) and np.isfinite(pv_f3):
            gate_pvals["P2-F3"] = float(pv_f3)
        gate_inputs["P2-F3"] = {
            "primary_run": primary_mbert["run_id"],
            "rel_ece_vs_temp": float(h2["rel_ece_vs_temp"]),
            "rel_brier_vs_temp": float(h2["rel_brier_vs_temp"]),
            "rel_ece_vs_static_qats": float(h2["rel_ece_vs_static_qats"]),
            "clean_ece_drift": float(h2["clean_ece_drift"]) if np.isfinite(h2["clean_ece_drift"]) else 0.0,
            "dose_spearman_rho": float(h2["dose_transfer_spearman_rho"])
            if np.isfinite(h2["dose_transfer_spearman_rho"])
            else 0.0,
            "monotonic_abstention_k12": bool(h2["monotonic_abstention_k12"]),
            "p_key": "P2-F3",
        }

    # --- P2-F4: H3a SS-MCP ESL Fairness + Negative Control ---
    f4_input, pv_f4 = compute_p2_f4_gate_input(primary_mbert)
    if f4_input is not None:
        if pv_f4 is not None:
            gate_pvals["P2-F4"] = float(pv_f4)
        gate_inputs["P2-F4"] = f4_input

    # --- P2-F5: H3b PS-WCP / Composed SS-WCP Shift Coverage ---
    if primary_mbert is not None and "h3b_shift_coverage" in primary_mbert.get("h3_conformal", {}):
        st_b = primary_mbert["h3_conformal"]["h3b_shift_coverage"]
        if all(k in st_b for k in ("rate_100pct", "rate_30pct", "rate_10pct")):
            v100 = st_b["rate_100pct"]["variants"]["ss_wcp_full"]
            v30 = st_b["rate_30pct"]["variants"]["ss_wcp_full"]
            v10 = st_b["rate_10pct"]["variants"]["ss_wcp_full"]
            pv_f5 = (st_b["rate_100pct"].get("paired_diff_ss_wcp_minus_mahal_aurc") or {}).get("p_two_sided")
            if isinstance(pv_f5, (int, float)) and np.isfinite(pv_f5):
                gate_pvals["P2-F5"] = float(pv_f5)
            gate_inputs["P2-F5"] = {
                "primary_run": primary_mbert["run_id"],
                "cov_pure_100": float(v100["coverage"]),
                "cov_mixed_30": float(v30["coverage"]),
                "cov_mixed_10": float(v10["coverage"]),
                "min_n_eff_ratio": float(min(v100["n_eff_ratio"], v30["n_eff_ratio"], v10["n_eff_ratio"])),
                "rel_aurc_vs_mahalanobis": float(v100["rel_aurc_vs_mahalanobis"]),
                "p_key": "P2-F5",
            }

    # --- P2-F6: H4 Manifold Contraction (Early-Kill Gated) ---
    if h4_out.get("available"):
        pv_f6 = (h4_out.get("paired_diff_vel_minus_base_para_ece") or {}).get("p_two_sided")
        if isinstance(pv_f6, (int, float)) and np.isfinite(pv_f6):
            gate_pvals["P2-F6"] = float(pv_f6)
            all_confirmatory_pvals["h4_velocity:vel_vs_base_para_ece"] = float(pv_f6)
        gate_inputs["P2-F6"] = {
            "pilot_auroc": float(h4_out["pilot_auroc"]) if np.isfinite(h4_out["pilot_auroc"]) else 0.5,
            "pilot_verdict": h4_out.get("pilot_verdict"),
            "rel_esl_fpr_reduction": float(h4_out["rel_esl_fpr_reduction"]),
            "rel_k2_ece_reduction": float(h4_out["rel_k2_ece_reduction"]),
            "abs_k2_ece_gain": float(h4_out["abs_k2_ece_gain"]),
            "p_key": "P2-F6",
        }
    elif "pilot_auroc" in h4_out and np.isfinite(float(h4_out["pilot_auroc"])):
        gate_inputs["P2-F6"] = {
            "pilot_auroc": float(h4_out["pilot_auroc"]),
            "pilot_verdict": h4_out.get("pilot_verdict"),
            "rel_esl_fpr_reduction": 0.0,
            "rel_k2_ece_reduction": 0.0,
            "abs_k2_ece_gain": 0.0,
        }

    # --- P2-F7: Engineering & Phase 1 Preservation Gate ---
    gate_inputs["P2-F7"] = check_engineering_gate(
        repo_root=repo_root,
        pytest_returncode=pytest_returncode,
        phase1_base_ref=phase1_base_ref,
        storage_limit_bytes=storage_limit_bytes,
    )
    gate_inputs["p_values"] = gate_pvals

    gates, holm_gates = p_report2.evaluate_phase2_gates([], gate_inputs=gate_inputs, holm_alpha=alpha_fwer)

    holm_all = (
        p_met.holm_bonferroni(all_confirmatory_pvals, alpha=alpha_fwer)
        if all_confirmatory_pvals
        else {"raw_p": {}, "adjusted_p": {}, "reject": {}, "alpha": float(alpha_fwer)}
    )
    holm_summary = {
        "alpha_fwer": float(alpha_fwer),
        "gate_family": holm_gates,
        "all_confirmatory": {
            "alpha": float(holm_all["alpha"]),
            "tests": {
                k: {
                    "raw_p": float(holm_all["raw_p"][k]),
                    "adjusted_p": float(holm_all["adjusted_p"][k]),
                    "reject": bool(holm_all["reject"][k]),
                }
                for k in sorted(holm_all["raw_p"].keys())
            },
        },
    }
    return gates, holm_summary, gate_inputs


# ---------------------------------------------------------------------------
# Publication-grade Okabe-Ito Matplotlib Figures (delegated to make_figures_p2)
# ---------------------------------------------------------------------------

def generate_figures(summary: Dict[str, Any], fig_dir: Path) -> Dict[str, Any]:
    """Generate all 4 Okabe-Ito publication figures (PNG 300 DPI + SVG)."""
    info = p2_figs.generate_all_figures(summary, fig_dir)
    if not info.get("available"):
        log(f"Skipping figure generation cleanly ({info.get('reason', 'unavailable')}).")
    return info


# ---------------------------------------------------------------------------
# Markdown + CSV Tables (delegated to pure-NumPy parsec.report_p2)
# ---------------------------------------------------------------------------

def render_tables_and_csv(
    summary: Dict[str, Any],
    out_dir: Path,
    csv_dir: Optional[Path] = None,
) -> Dict[str, List[Path]]:
    """Render GFM-validated Markdown tables and CSV exports via ``parsec.report_p2``."""
    return p_report2.render_w7_tables(
        summary,
        out_dir=out_dir,
        csv_dir=csv_dir if csv_dir is not None else (out_dir / "tables"),
    )


def render_markdown_tables(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    """Backwards-compatible wrapper returning written Markdown table paths."""
    return render_tables_and_csv(summary, out_dir)["markdown"]


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def _select_para_aug_run(
    runs_out: Dict[str, Any], primary_run: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """Select canonical non-barred para_aug run (matches primary backbone & prefers seed 42)."""
    cands = [
        (rid, r)
        for rid, r in sorted(runs_out.items())
        if (not r.get("barred_from_raid_ood_claims", False))
        and ("para_aug" in rid or str(r.get("meta", {}).get("regime", "")) == "para_aug")
    ]
    if not cands:
        return None
    preferred_prefixes: List[str] = []
    if primary_run is not None:
        pmk = str(primary_run.get("meta", {}).get("model_key", ""))
        if pmk:
            preferred_prefixes.append(pmk)
    for pref in ("mbert_large", "deberta_large", "kev_fitted"):
        if pref not in preferred_prefixes:
            preferred_prefixes.append(pref)
    for pref in preferred_prefixes:
        pool = [(rid, r) for rid, r in cands if rid.startswith(pref)]
        if not pool:
            continue
        for rid, r in pool:
            if rid.endswith("_s42") or r.get("meta", {}).get("seed") == 42:
                return r
        return pool[0][1]
    return cands[0][1]


def _parse_run_group(run_id: str, meta: Dict[str, Any]) -> Tuple[str, str, str, Optional[int]]:
    """Return ``(group_key, model_key, regime, seed)`` without key collisions across seeds."""
    mk = str(meta.get("model_key") or "").strip()
    reg = str(meta.get("regime") or "").strip()
    seed_raw = meta.get("seed")
    seed: Optional[int] = int(seed_raw) if isinstance(seed_raw, (int, np.integer)) else None

    m = _RUN_SEED_RE.match(run_id)
    if m:
        mk = mk or m.group("model_key")
        reg = reg or m.group("regime")
        if seed is None:
            seed = int(m.group("seed"))
    else:
        mk = mk or run_id
        reg = reg or "reference"

    group_key = f"{mk}_{reg}" if reg in ("clean_fit", "para_aug") else mk
    return group_key, mk, reg, seed


def _agg_scalar(values: Sequence[Any]) -> Optional[Dict[str, Any]]:
    finite = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not finite:
        return None
    arr = np.asarray(finite, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _aggregate_multi_seed_runs(runs_out: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate multi-seed runs (e.g. seeds 42, 1337, 2026) cleanly by ``(model_key, regime)``."""
    grouped: Dict[str, List[Tuple[str, Dict[str, Any], str, str, Optional[int]]]] = {}
    for rid, rdata in sorted(runs_out.items()):
        gkey, mk, reg, seed = _parse_run_group(rid, rdata.get("meta") or {})
        grouped.setdefault(gkey, []).append((rid, rdata, mk, reg, seed))

    aggregates: Dict[str, Any] = {}
    for gkey in sorted(grouped.keys()):
        members = grouped[gkey]
        mk = members[0][2]
        reg = members[0][3]
        barred = any(bool(m[1].get("barred_from_raid_ood_claims", False)) for m in members)
        seeds = sorted({int(m[4]) for m in members if m[4] is not None})
        run_ids = sorted(m[0] for m in members)

        # H1 strata multi-seed mean/std (respecting RAID OOD contamination bar)
        h1_agg: Dict[str, Any] = {}
        all_strata = sorted({s for _, r, _, _, _ in members for s in (r.get("h1_strata") or {}).keys()})
        for sname in all_strata:
            if barred and sname in RAID_OOD_STRATA:
                h1_agg[sname] = {"excluded_from_raid_ood_claims": True}
                continue
            entries = [r["h1_strata"][sname] for _, r, _, _, _ in members if sname in (r.get("h1_strata") or {})]
            if not entries:
                continue
            h1_agg[sname] = {
                "auroc": _agg_scalar([e.get("auroc") for e in entries]),
                "ece_db": _agg_scalar([e.get("ece_db") for e in entries]),
                "brier": _agg_scalar([e.get("brier") for e in entries]),
                "tpr_1pct": _agg_scalar([(e.get("transferred_1pct") or {}).get("tpr") for e in entries]),
                "fpr_1pct": _agg_scalar([(e.get("transferred_1pct") or {}).get("fpr") for e in entries]),
                "risk_1pct": _agg_scalar([(e.get("transferred_1pct") or {}).get("risk") for e in entries]),
            }

        # H2 D-QATS multi-seed mean/std
        h2_entries = [r["h2_survival"] for _, r, _, _, _ in members if (r.get("h2_survival") or {}).get("available")]
        h2_agg: Optional[Dict[str, Any]] = None
        if h2_entries:
            h2_agg = {
                "dqats_ood_ece_db": _agg_scalar(
                    [(((e.get("by_calibrator") or {}).get("dqats") or {}).get("overall_ood_traj") or {}).get("ece_db") for e in h2_entries]
                ),
                "dqats_ood_brier": _agg_scalar(
                    [(((e.get("by_calibrator") or {}).get("dqats") or {}).get("overall_ood_traj") or {}).get("brier") for e in h2_entries]
                ),
                "tscale_ood_ece_db": _agg_scalar(
                    [(((e.get("by_calibrator") or {}).get("global_tscale") or {}).get("overall_ood_traj") or {}).get("ece_db") for e in h2_entries]
                ),
                "dose_transfer_spearman_rho": _agg_scalar([e.get("dose_transfer_spearman_rho") for e in h2_entries]),
                "rel_ece_vs_temp": _agg_scalar([e.get("rel_ece_vs_temp") for e in h2_entries]),
                "clean_ece_drift": _agg_scalar([e.get("clean_ece_drift") for e in h2_entries]),
            }

        # H3a SS-MCP & raw_ts ESL cohort multi-seed mean/std
        h3a_entries = [
            (r.get("h3_conformal") or {}).get("h3a_esl_fairness")
            for _, r, _, _, _ in members
            if (r.get("h3_conformal") or {}).get("h3a_esl_fairness")
        ]
        h3a_agg: Optional[Dict[str, Any]] = None
        if h3a_entries:
            ss_list = [(e.get("variants") or {}).get("ss_mcp_h3a") or {} for e in h3a_entries]
            h3a_agg = {
                "ss_mcp_worst_esl_fpr": _agg_scalar([v.get("worst_esl_fpr") for v in ss_list]),
                "ss_mcp_esl_abstain_rate": _agg_scalar([v.get("esl_abstain_rate") for v in ss_list]),
                "ss_mcp_neg_ctrl_abstain_rate": _agg_scalar([v.get("neg_ctrl_abstain_rate") for v in ss_list]),
                "ss_mcp_neg_ctrl_fpr": _agg_scalar([v.get("neg_ctrl_fpr") for v in ss_list]),
                "ss_mcp_clean_ai_tpr": _agg_scalar([v.get("clean_ai_tpr") for v in ss_list]),
                "raw_ts_cohort_fpr": {
                    ck: _agg_scalar([(((e.get("esl_cohort_fpr_ci") or {}).get("raw_ts") or {}).get(ck) or {}).get("point") for e in h3a_entries])
                    for ck in ("native", "esl_raw", "esl_edited")
                },
            }

        # H3b SS-WCP 100%-shift multi-seed mean/std
        h3b_entries = [
            ((r.get("h3_conformal") or {}).get("h3b_shift_coverage") or {}).get("rate_100pct")
            for _, r, _, _, _ in members
            if ((r.get("h3_conformal") or {}).get("h3b_shift_coverage") or {}).get("rate_100pct")
        ]
        h3b_agg: Optional[Dict[str, Any]] = None
        if h3b_entries:
            v100_list = [(e.get("variants") or {}).get("ss_wcp_full") or {} for e in h3b_entries]
            h3b_agg = {
                "ss_wcp_coverage_100pct": _agg_scalar([v.get("coverage") for v in v100_list]),
                "ss_wcp_abstain_rate_100pct": _agg_scalar([v.get("abstain_rate") for v in v100_list]),
                "ss_wcp_aurc_100pct": _agg_scalar([v.get("aurc") for v in v100_list]),
                "ss_wcp_n_eff_ratio_100pct": _agg_scalar([v.get("n_eff_ratio") for v in v100_list]),
                "ss_wcp_rel_aurc_vs_mahal_100pct": _agg_scalar([v.get("rel_aurc_vs_mahalanobis") for v in v100_list]),
            }

        aggregates[gkey] = {
            "group_key": gkey,
            "model_key": mk,
            "regime": reg,
            "seeds": seeds,
            "n_seeds": int(len(run_ids)),
            "run_ids": run_ids,
            "barred_from_raid_ood_claims": barred,
            "h1_strata": h1_agg,
            "h2_dqats": h2_agg,
            "h3a_ss_mcp": h3a_agg,
            "h3b_ss_wcp_100pct": h3b_agg,
        }
    return aggregates


def _analyze_npz_worker(
    npz_path_str: str,
    zs_path_str: Optional[str],
    n_resamples: int,
    min_stratum_size: int,
    eff_human_stratum: int,
) -> Tuple[str, Dict[str, Any]]:
    npz_p = Path(npz_path_str)
    zs_arch = load_npz_archive(Path(zs_path_str)) if zs_path_str else None
    arch = load_npz_archive(npz_p)
    res = analyze_backbone_run(
        arch,
        zs_archive=zs_arch,
        n_resamples=n_resamples,
        min_stratum_size=min_stratum_size,
        min_human_stratum_size=eff_human_stratum,
    )
    return npz_p.stem, res


def run_w7_pipeline(
    pred_dir: Path,
    out_dir: Path,
    n_resamples: int = 2000,
    min_stratum_size: int = 250,
    min_human_stratum_size: Optional[int] = None,
    alpha_fwer: float = 0.05,
    skip_figures: bool = False,
    workers: int = 1,
    pytest_returncode: Optional[int] = None,
    phase1_base_ref: Optional[str] = None,
    storage_limit_bytes: int = PHASE2_STORAGE_LIMIT_BYTES,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    eff_human_stratum = (
        int(min_stratum_size) if min_human_stratum_size is None else int(min_human_stratum_size)
    )

    all_npzs = sorted(pred_dir.glob("*.npz"))
    if not all_npzs:
        raise FileNotFoundError(f"No archived .npz prediction files found in {pred_dir}")

    zs_archive: Optional[Dict[str, Any]] = None
    zs_path = pred_dir / "zs_surprisal.npz"
    if zs_path.is_file():
        zs_archive = load_npz_archive(zs_path)

    backbone_npzs = [p for p in all_npzs if not p.name.startswith("h4_velocity")]
    runs_out: Dict[str, Any] = {}
    if workers > 1 and len(backbone_npzs) > 1:
        log(f"Analyzing {len(backbone_npzs)} backbone archives across {workers} CPU workers...")
        zs_str = str(zs_path) if zs_path.is_file() else None
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futs = [
                (
                    npz_p,
                    pool.submit(
                        _analyze_npz_worker,
                        str(npz_p),
                        zs_str,
                        n_resamples,
                        min_stratum_size,
                        eff_human_stratum,
                    ),
                )
                for npz_p in backbone_npzs
            ]
            for npz_p, fut in futs:
                stem, res = fut.result()
                log(f"Finished {npz_p.name}")
                out_key = str(res["run_id"])
                if out_key in runs_out:
                    out_key = stem
                    res["run_id"] = out_key
                runs_out[out_key] = res
    else:
        for npz_p in backbone_npzs:
            log(f"Analyzing {npz_p.name}...")
            arch = load_npz_archive(npz_p)
            res = analyze_backbone_run(
                arch,
                zs_archive=zs_archive,
                n_resamples=n_resamples,
                min_stratum_size=min_stratum_size,
                min_human_stratum_size=eff_human_stratum,
            )
            out_key = str(res["run_id"])
            if out_key in runs_out:
                out_key = npz_p.stem
                res["run_id"] = out_key
            runs_out[out_key] = res

    h4_out = analyze_h4_velocity(pred_dir, n_resamples=n_resamples, out_dir=out_dir)
    gates, holm_summary, _ = build_gates_and_holm(
        runs_out,
        h4_out,
        alpha_fwer=alpha_fwer,
        pytest_returncode=pytest_returncode,
        phase1_base_ref=phase1_base_ref,
        storage_limit_bytes=storage_limit_bytes,
    )
    seed_aggregates = _aggregate_multi_seed_runs(runs_out)

    # Top-level RAID OOD Contamination Guard & Headlines (strictly excluding barred runs)
    barred_runs = sorted(rid for rid, r in runs_out.items() if r.get("barred_from_raid_ood_claims", False))
    raid_ood_headline_runs = sorted(
        rid for rid, r in runs_out.items() if not r.get("barred_from_raid_ood_claims", False)
    )
    raid_ood_headlines: Dict[str, Any] = {}
    for rid in raid_ood_headline_runs:
        st = runs_out[rid].get("h1_strata", {})
        raid_ood_headlines[rid] = {
            sname: {
                "ece_db": st[sname]["ece_db"],
                "auroc": st[sname]["auroc"],
                "brier": st[sname]["brier"],
                "tpr_1pct": st[sname]["transferred_1pct"]["tpr"],
                "fpr_1pct": st[sname]["transferred_1pct"]["fpr"],
                "risk_1pct": st[sname]["transferred_1pct"]["risk"],
            }
            for sname in ("eval_clean_id", *RAID_OOD_STRATA)
            if sname in st
        }

    # Top-level Dual Raw vs NFKC summary
    unicode_norm_summary = {
        rid: {
            att: {
                "raw_ece_db": rec["raw"]["ece_db"],
                "nfkc_ece_db": rec["nfkc"]["ece_db"],
                "raw_tpr_1pct": rec["raw"]["transferred_1pct"]["tpr"],
                "nfkc_tpr_1pct": rec["nfkc"]["transferred_1pct"]["tpr"],
                "delta_nfkc_minus_raw": rec["delta_nfkc_minus_raw"],
            }
            for att, rec in r["unicode_norm_audit"].get("by_attack", {}).items()
        }
        for rid, r in sorted(runs_out.items())
        if r.get("unicode_norm_audit", {}).get("available")
    }

    # Top-level Defense Pareto comparison (primary clean_fit vs optional para_aug)
    primary_for_pareto = _select_primary_run(runs_out, "mbert_large")
    if primary_for_pareto is None and raid_ood_headline_runs:
        primary_for_pareto = runs_out[raid_ood_headline_runs[0]]
    para_aug_run = _select_para_aug_run(runs_out, primary_run=primary_for_pareto)
    defense_pareto_comparison = {
        "primary_run_id": primary_for_pareto["run_id"] if primary_for_pareto else None,
        "primary": primary_for_pareto.get("defense_pareto") if primary_for_pareto else None,
        "para_aug_run_id": para_aug_run["run_id"] if para_aug_run else None,
        "para_aug": para_aug_run.get("defense_pareto") if para_aug_run else None,
    }

    summary_raw = {
        "schema_version": 2,
        "contract": "parsec-phase2-w7-v2",
        "config": {
            "n_resamples": int(n_resamples),
            "bootstrap_seed": 0,
            "alpha_fwer": float(alpha_fwer),
            "style_k_candidates": list(STYLE_K_CANDIDATES),
            "min_stratum_size": int(min_stratum_size),
            "min_human_stratum_size": int(eff_human_stratum),
        },
        "contamination_guard": {
            "barred_runs": barred_runs,
            "raid_ood_headline_runs": raid_ood_headline_runs,
            "allowed_ood_evals_for_barred": list(ALLOWED_OOD_EVALS_BARRED),
            "policy": (
                "Runs flagged barred_from_raid_ood_claims=True are excluded from all RAID OOD "
                "headlines, RAID OOD figures, and P2-F1/P2-F2 gates, and evaluated OOD only on "
                "unseen paraphrasers (OLMo-2/Mistral), ESL, and MAGE."
            ),
        },
        "raid_ood_headlines": raid_ood_headlines,
        "unicode_norm_audit": unicode_norm_summary,
        "defense_pareto_comparison": defense_pareto_comparison,
        "seed_aggregates": seed_aggregates,
        "runs": runs_out,
        "h4_velocity": h4_out,
        "gates": gates,
        "holm_bonferroni": holm_summary,
    }
    summary = _json_clean(summary_raw)

    summary_path = out_dir / "summary_p2.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    table_bundle = render_tables_and_csv(summary, out_dir, csv_dir=out_dir / "tables")
    tables = table_bundle["markdown"]
    csv_tables = table_bundle["csv"]
    if skip_figures:
        fig_info: Dict[str, Any] = {"available": False, "created": [], "reason": "skipped via --skip-figures"}
    else:
        fig_info = generate_figures(summary, fig_dir)

    p_report2.write_phase2_manifest(
        out_dir=out_dir,
        summary_path=summary_path,
        input_paths=all_npzs,
        markdown_tables=tables,
        csv_tables=csv_tables,
        figure_dir=fig_dir,
        figure_names=fig_info.get("created", []),
        figures_available=bool(fig_info.get("available", False)),
        contract="parsec-phase2-w7-v2",
        manifest_name="manifest_p2.json",
    )
    log(
        f"Done. Wrote {summary_path.name}, {len(tables)} md tables, {len(csv_tables)} csv tables, "
        f"{len(fig_info.get('created', []))} figures, manifest_p2.json."
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W7 Offline CPU Analysis.")
    ap.add_argument("--pred-dir", default=str(_REPO_ROOT / "results" / "phase2" / "predictions"))
    ap.add_argument("--out-dir", default=str(_REPO_ROOT / "results" / "phase2"))
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--min-stratum-size", type=int, default=250)
    ap.add_argument(
        "--min-human-stratum-size",
        type=int,
        default=None,
        help="Minimum human (y=0) count per style stratum on calib_fit (defaults to --min-stratum-size).",
    )
    ap.add_argument("--alpha-fwer", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes across backbone .npz files.")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument(
        "--use-report-p2",
        action="store_true",
        help="Delegate table/manifest rendering directly to parsec.report_p2.build_phase2_report.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)

    if args.use_report_p2 and hasattr(p_report2, "build_phase2_report"):
        log("Delegating to parsec.report_p2.build_phase2_report...")
        p_report2.build_phase2_report(
            pred_dir=pred_dir,
            out_dir=out_dir,
            bootstrap_resamples=args.n_resamples,
        )
        return 0

    run_w7_pipeline(
        pred_dir=pred_dir,
        out_dir=out_dir,
        n_resamples=args.n_resamples,
        min_stratum_size=args.min_stratum_size,
        min_human_stratum_size=args.min_human_stratum_size,
        alpha_fwer=args.alpha_fwer,
        skip_figures=args.skip_figures,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
