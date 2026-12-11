"""Deterministic Phase 2 reporting plane (``parsec-report-v2``).

Pure-NumPy + stdlib reporter that reads archived Phase 2 ``.npz`` prediction
files under ``pred_dir`` (or renders from an already-computed W7 summary dict),
computes pre-registered Phase 2 metrics, cluster bootstraps, Holm-Bonferroni
FWER adjustments, and Gates ``P2-F1``..``P2-F7``, and writes wall-clock-free
artifacts:

* ``summary_p2.json``
* ``table_main.md`` (with ``desklib`` RAID-OOD contamination bar & ``eval_unicode_norm`` audit)
* ``table_esl.md`` (with Native vs ESL vs Human-Edited subgroup disparity)
* ``table_survival.md`` (multi-dose ``k=0..4`` + OOD paraphrasers)
* ``table_defenses.md`` (SS-WCP ablations, H4 velocity ``PILOT_PASS``/``PILOT_KILL``, Gates ``P2-F1``..``P2-F7``)
* CSV table exports under ``<out_dir>/tables/``
* ``manifest_p2_report.json`` and ``manifest_p2.json`` (SHA-256 verified via :mod:`parsec.manifest`)

Reporting never fits calibrators or temperatures on evaluation data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from parsec import bootstrap as _bootstrap
from parsec import manifest as _manifest
from parsec import metrics as _metrics
from parsec.shift_conformal import encode_tau_json

__all__ = [
    "REPORT_P2_CONTRACT",
    "Phase2ReportError",
    "sanitize_gfm_cell",
    "render_gfm_table",
    "validate_gfm_markdown",
    "write_csv_table",
    "is_barred_from_raid_ood",
    "classify_h4_pilot_verdict",
    "load_phase2_cell",
    "evaluate_phase2_gates",
    "render_w7_tables",
    "write_phase2_manifest",
    "build_phase2_report",
    "build_parser",
    "main",
]

REPORT_P2_CONTRACT = "parsec-report-v2"
N_BINS = 15
FPR_PRIMARY = 0.01
FPR_SECONDARY = 0.05
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_ALPHA = 0.05
BOOTSTRAP_SEED = 0
HOLM_ALPHA = 0.05
VALID_SLICES = ("main", "esl", "survival", "defense", "negative_control", "eval_unicode_norm")

_CONFORMAL_ABLATION_ORDER = (
    "global_split",
    "length_mcp_2505_05084",
    "ss_mcp_h3a",
    "ps_wcp_h3b",
    "ss_wcp_full",
)
_CALIBRATOR_ORDER = (
    "global_tscale",
    "platt",
    "dirichlet",
    "isotonic",
    "spline",
    "static_qats",
    "dqats",
)
_RAID_OOD_CONDITION_TOKENS = ("ood", "paraphrase", "dipper", "non_paraphrase")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_GFM_SEP_RE = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+$")


class Phase2ReportError(Exception):
    """Actionable input or validation error for ``parsec-report-v2``."""


# ---------------------------------------------------------------------------
# JSON, GFM table, CSV & guard helpers (strict, wall-clock-free)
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


def _fmt_ci(ci: dict | None, decimals: int = 4) -> str:
    if not ci:
        return "n/a"
    pts = [ci.get("point"), ci.get("lo"), ci.get("hi")]
    if any(v is None for v in pts):
        return "n/a"
    vals = [float(v) for v in pts]
    if not all(np.isfinite(v) for v in vals):
        return "n/a"
    return f"{vals[0]:.{decimals}f} [{vals[1]:.{decimals}f}, {vals[2]:.{decimals}f}]"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_gfm_cell(value: Any) -> str:
    """Sanitize a cell for 100% valid GitHub Flavored Markdown tables.

    Enforces:
    - single-line text (newlines/tabs normalized to spaces)
    - zero unescaped ``|`` characters
    - zero raw ``$`` characters (encoded as ``&#36;``)
    - zero bare ``%`` characters (normalized to ``pct``)
    """
    if value is None:
        raw = "n/a"
    else:
        raw = str(value)
    text = raw.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ").strip()
    text = _UNESCAPED_PIPE_RE.sub(r"\\|", text)
    text = text.replace("$", "&#36;")
    text = text.replace("%", "pct")
    return text


def render_gfm_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render a strict, column-aligned GitHub Flavored Markdown table."""
    if not headers:
        raise Phase2ReportError("GFM table requires at least one header column")
    clean_headers = [sanitize_gfm_cell(h) for h in headers]
    ncols = len(clean_headers)
    clean_rows: list[list[str]] = []
    for idx, row in enumerate(rows):
        if len(row) != ncols:
            raise Phase2ReportError(
                f"GFM table row {idx} has {len(row)} columns, expected {ncols}"
            )
        clean_rows.append([sanitize_gfm_cell(c) for c in row])

    widths = [max(3, len(h)) for h in clean_headers]
    for r in clean_rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(clean_headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(ncols)) + " |",
    ]
    for r in clean_rows:
        lines.append("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(r)) + " |")
    return "\n".join(lines)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    return render_gfm_table(headers, rows)


def _split_gfm_row(line: str) -> list[str]:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return []
    inner = stripped[1:-1]
    return _UNESCAPED_PIPE_RE.split(inner)


def validate_gfm_markdown(text: str) -> list[str]:
    """Validate every Markdown table in ``text`` for strict GFM hygiene.

    Returns a list of human-readable violations (empty list means 100% valid).
    """
    violations: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            block_start = i + 1
            block: list[tuple[int, str]] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append((i + 1, lines[i]))
                i += 1
            if len(block) < 2:
                violations.append(f"line {block_start}: table block missing separator row")
                continue
            header_ln, header_line = block[0]
            sep_ln, sep_line = block[1]
            header_cols = _split_gfm_row(header_line)
            if not header_cols:
                violations.append(f"line {header_ln}: malformed GFM header row")
                continue
            expected_cols = len(header_cols)
            if not _GFM_SEP_RE.match(sep_line.strip()):
                violations.append(f"line {sep_ln}: malformed GFM separator row")
            sep_cols = _split_gfm_row(sep_line)
            if len(sep_cols) != expected_cols:
                violations.append(
                    f"line {sep_ln}: separator column count {len(sep_cols)} != header {expected_cols}"
                )
            for ln, row_line in block:
                if "$" in row_line:
                    violations.append(f"line {ln}: raw '$' found in GFM table row")
                if "%" in row_line:
                    violations.append(f"line {ln}: bare '%' found in GFM table row")
                row_cols = _split_gfm_row(row_line)
                if len(row_cols) != expected_cols:
                    violations.append(
                        f"line {ln}: column count {len(row_cols)} != expected {expected_cols} "
                        "(check unescaped '|')"
                    )
        else:
            i += 1
    return violations


def _clean_csv_val(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    if len(s) >= 2 and s.startswith("`") and s.endswith("`"):
        s = s[1:-1]
    return s


def write_csv_table(
    path: str | Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> Path:
    """Write a deterministic UTF-8 CSV table with Unix ``\\n`` line endings."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    clean_headers = [_clean_csv_val(h) for h in headers]
    ncols = len(clean_headers)
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(clean_headers)
        for idx, row in enumerate(rows):
            if len(row) != ncols:
                raise Phase2ReportError(
                    f"CSV {dest.name} row {idx} has {len(row)} columns, expected {ncols}"
                )
            writer.writerow([_clean_csv_val(c) for c in row])
    return dest


def is_barred_from_raid_ood(run_id: str, meta: dict | None = None) -> bool:
    """Return True if a detector is RAID-trained and barred from RAID OOD claims."""
    m = meta or {}
    if bool(m.get("barred_from_raid_ood_claims", False)):
        return True
    rid_l = str(run_id).lower()
    repo_l = str(m.get("hf_repo", "")).lower()
    return ("desklib" in rid_l) or ("desklib" in repo_l)


def classify_h4_pilot_verdict(h4_data: dict | None) -> str:
    """Classify H4 velocity pilot verdict as ``PILOT_PASS``, ``PILOT_KILL``, or ``NOT_RUN``."""
    if not isinstance(h4_data, dict):
        return "NOT_RUN"
    explicit = h4_data.get("pilot_verdict")
    if isinstance(explicit, str) and explicit.strip():
        up = explicit.strip().upper()
        if up in ("PILOT_PASS", "PILOT_KILL", "NOT_RUN"):
            return up
    pilot_auc = h4_data.get("pilot_auroc")
    if pilot_auc is not None:
        try:
            val = float(pilot_auc)
            if np.isfinite(val):
                return "PILOT_KILL" if val < 0.60 else "PILOT_PASS"
        except (TypeError, ValueError):
            pass
    if h4_data.get("available"):
        return "PILOT_PASS"
    return "NOT_RUN"


def _write_validated_markdown(path: Path, content: str) -> Path:
    violations = validate_gfm_markdown(content)
    if violations:
        raise Phase2ReportError(
            f"{path.name}: invalid GFM markdown generated: {'; '.join(violations[:5])}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Prediction archive loading (parsec-report-v2 standalone mode)
# ---------------------------------------------------------------------------

def _scalar_str(z, key: str, default: str = "") -> str:
    if key not in z.files:
        return default
    raw = np.asarray(z[key]).tolist()
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)


def _scalar_int(z, key: str, default: int | None = None) -> int | None:
    if key not in z.files:
        return default
    try:
        return int(np.asarray(z[key]).tolist())
    except (TypeError, ValueError) as exc:
        raise Phase2ReportError(f"invalid integer metadata {key!r}: {exc}") from None


def _scalar_float(z, key: str, default: float | None = None) -> float | None:
    if key not in z.files:
        return default
    try:
        return float(np.asarray(z[key]).tolist())
    except (TypeError, ValueError) as exc:
        raise Phase2ReportError(f"invalid float metadata {key!r}: {exc}") from None


def _scalar_bool(z, key: str, default: bool = False) -> bool:
    if key not in z.files:
        return default
    raw = np.asarray(z[key]).tolist()
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, (int, float)):
        return bool(raw)
    s = str(raw).strip().lower()
    return s in ("1", "true", "yes")


def _infer_slice_type(path: Path, explicit: str) -> str:
    if explicit:
        if explicit not in VALID_SLICES:
            raise Phase2ReportError(
                f"{path.name}: unknown slice_type {explicit!r}; expected one of {VALID_SLICES}"
            )
        return explicit
    stem = path.stem.lower()
    for prefix in ("eval_unicode_norm", "negative_control", "esl", "survival", "defense"):
        if stem.startswith(prefix + "__") or f"__{prefix}__" in stem:
            return prefix
    return "main"


def load_phase2_cell(path: str | Path) -> dict:
    """Load and validate one Phase 2 ``.npz`` prediction archive."""
    p = Path(path)
    try:
        z = np.load(p, allow_pickle=False)
    except Exception as exc:
        raise Phase2ReportError(f"{p.name}: cannot read .npz ({exc})") from None
    if not isinstance(z, np.lib.npyio.NpzFile):
        raise Phase2ReportError(f"{p.name}: expected .npz archive, not standalone .npy")

    with z:
        names = set(z.files)
        if "y_true" not in names or "y_prob" not in names:
            raise Phase2ReportError(
                f"{p.name}: Phase 2 prediction archives must contain 'y_true' and 'y_prob'"
            )
        y_true = np.asarray(z["y_true"])
        if y_true.ndim != 1 or y_true.size == 0:
            raise Phase2ReportError(f"{p.name}: y_true must be non-empty 1-D")
        uniq = set(np.unique(y_true).tolist())
        if not uniq.issubset({0, 1, 0.0, 1.0, False, True}):
            raise Phase2ReportError(f"{p.name}: y_true must be binary 0/1")
        y = y_true.astype(int)
        n = int(y.size)

        y_prob = np.asarray(z["y_prob"], dtype=float)
        if y_prob.ndim != 1 or y_prob.shape[0] != n:
            raise Phase2ReportError(f"{p.name}: y_prob shape {y_prob.shape} mismatches y_true ({n},)")
        if not np.all(np.isfinite(y_prob)):
            raise Phase2ReportError(f"{p.name}: y_prob contains non-finite values")
        if y_prob.min() < -1e-9 or y_prob.max() > 1.0 + 1e-9:
            raise Phase2ReportError(f"{p.name}: y_prob outside [0, 1]")
        prob = np.clip(y_prob, 0.0, 1.0)

        slice_type = _infer_slice_type(p, _scalar_str(z, "slice_type", ""))
        backbone = _scalar_str(z, "backbone", "") or _scalar_str(z, "rung", "") or p.stem.split("__")[0]
        regime = _scalar_str(z, "regime", "clean_fit")
        condition = _scalar_str(z, "condition", "") or _scalar_str(z, "attack", "clean")
        seed = _scalar_int(z, "seed", 0)
        calibrator = _scalar_str(z, "calibrator", "global_temp")
        defense = _scalar_str(z, "defense", "none")
        paraphraser = _scalar_str(z, "paraphraser", "none")
        stream_mix = _scalar_str(z, "stream_mix", "pure_100")
        dose_k = _scalar_int(z, "dose_k", None)
        ref_group = _scalar_str(z, "ref_group", "") or None
        barred_flag = _scalar_bool(z, "barred_from_raid_ood_claims", False) or is_barred_from_raid_ood(backbone)
        pilot_verdict = _scalar_str(z, "pilot_verdict", "") or None

        source_ids = None
        if "source_ids" in names:
            sids = np.asarray(z["source_ids"])
            if sids.ndim != 1 or sids.shape[0] != n:
                raise Phase2ReportError(f"{p.name}: source_ids shape mismatch")
            source_ids = sids

        groups = None
        if "groups" in names:
            grp = np.asarray(z["groups"])
            if grp.ndim != 1 or grp.shape[0] != n:
                raise Phase2ReportError(f"{p.name}: groups shape mismatch")
            groups = grp

        abstain = None
        if "abstain" in names:
            ab = np.asarray(z["abstain"], dtype=bool)
            if ab.ndim != 1 or ab.shape[0] != n:
                raise Phase2ReportError(f"{p.name}: abstain shape mismatch")
            abstain = ab

        conf = None
        if "conf" in names:
            cf = np.asarray(z["conf"], dtype=float)
            if cf.ndim != 1 or cf.shape[0] != n or not np.all(np.isfinite(cf)):
                raise Phase2ReportError(f"{p.name}: conf must be finite 1-D matching y_true")
            conf = cf

        tau_transferred = _scalar_float(z, "tau", None)
        conformal_coverage = _scalar_float(z, "conformal_coverage", None)
        n_eff_ratio = _scalar_float(z, "n_eff_ratio", None)
        tv_bound = _scalar_float(z, "tv_bound", None)
        unbounded_frac = _scalar_float(z, "unbounded_frac", None)
        pilot_auroc = _scalar_float(z, "pilot_auroc", None)

        d_hat = None
        dose_k_arr = None
        if "d_hat" in names:
            dh = np.asarray(z["d_hat"], dtype=float)
            if dh.ndim != 1 or dh.shape[0] != n or not np.all(np.isfinite(dh)):
                raise Phase2ReportError(f"{p.name}: d_hat must be finite 1-D matching y_true")
            d_hat = dh
        if "dose_k_arr" in names:
            dk = np.asarray(z["dose_k_arr"], dtype=float)
            if dk.ndim != 1 or dk.shape[0] != n or not np.all(np.isfinite(dk)):
                raise Phase2ReportError(f"{p.name}: dose_k_arr must be finite 1-D matching y_true")
            dose_k_arr = dk

        sets = None
        if "sets" in names:
            st = np.asarray(z["sets"], dtype=bool)
            if st.ndim != 2 or st.shape != (n, 2):
                raise Phase2ReportError(f"{p.name}: sets must have shape (n, 2)")
            sets = st

    return {
        "path": p,
        "file": p.name,
        "sha256": _file_sha256(p),
        "slice_type": slice_type,
        "backbone": backbone,
        "regime": regime,
        "condition": condition,
        "seed": int(seed if seed is not None else 0),
        "calibrator": calibrator,
        "defense": defense,
        "paraphraser": paraphraser,
        "stream_mix": stream_mix,
        "dose_k": dose_k,
        "ref_group": ref_group,
        "barred_from_raid_ood_claims": barred_flag,
        "pilot_verdict": pilot_verdict,
        "y_true": y,
        "y_prob": prob,
        "source_ids": source_ids,
        "groups": groups,
        "abstain": abstain,
        "conf": conf,
        "tau_transferred": tau_transferred,
        "conformal_coverage": conformal_coverage,
        "n_eff_ratio": n_eff_ratio,
        "tv_bound": tv_bound,
        "unbounded_frac": unbounded_frac,
        "pilot_auroc": pilot_auroc,
        "d_hat": d_hat,
        "dose_k_arr": dose_k_arr,
        "sets": sets,
    }


def _safe_ci(stat_fn, y, p, source_ids, n_resamples: int, alpha: float, seed: int) -> dict:
    try:
        if source_ids is not None:
            out = _bootstrap.cluster_bootstrap_ci(
                stat_fn, (y, p), source_ids,
                n_resamples=n_resamples, alpha=alpha, seed=seed,
            )
        else:
            out = _bootstrap.bootstrap_ci(
                stat_fn, (y, p),
                n_resamples=n_resamples, alpha=alpha, seed=seed,
            )
        out["status"] = "ok"
        return out
    except ValueError as exc:
        return {
            "point": None, "lo": None, "hi": None,
            "n_resamples": int(n_resamples), "n_usable": 0,
            "alpha": float(alpha), "seed": int(seed),
            "status": f"failed: {exc}",
        }


def _summarize_cell(cell: dict, bootstrap_resamples: int, bootstrap_alpha: float, bootstrap_seed: int) -> dict:
    y = cell["y_true"]
    p = cell["y_prob"]
    n = int(y.size)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    ece_db = _metrics.expected_calibration_error(y, p, n_bins=N_BINS, strategy="equal-width", debias=True)
    brier_dec = _metrics.brier_decomposition(y, p, n_bins=N_BINS)
    auroc_v = _metrics.auroc(y, p)
    auprc_v = _metrics.average_precision(y, p)

    try:
        oracle_01 = _metrics.selective_risk_coverage(y, p, target_fpr=FPR_PRIMARY)
        oracle_cov08 = _metrics.selective_risk_coverage(y, p, target_fpr=FPR_PRIMARY, coverage=0.8)
    except ValueError:
        oracle_01 = {"tau": float("nan"), "risk": float("nan"), "fpr": float("nan"), "tpr": float("nan")}
        oracle_cov08 = {"risk": float("nan")}

    tau_t = cell["tau_transferred"]
    if tau_t is not None:
        trans_01 = _metrics.eval_at_fixed_threshold(y, p, tau=tau_t)
        trans_cov08 = _metrics.eval_at_fixed_threshold(y, p, tau=tau_t, coverage=0.8)
        tau_json = encode_tau_json(tau_t)
        aurc_tau = tau_t
    else:
        trans_01 = None
        trans_cov08 = None
        tau_json = None
        aurc_tau = 0.5

    aurc_val = _metrics.aurc(y, p, conf=cell["conf"], tau=aurc_tau)

    group_disp = None
    if cell["groups"] is not None:
        eff_tau = tau_t if tau_t is not None else (
            oracle_01["tau"] if np.isfinite(oracle_01["tau"]) else 0.5
        )
        group_disp = _metrics.group_fpr_disparity(
            y, p, cell["groups"], tau=eff_tau,
            abstain_mask=cell["abstain"],
            ref_group=cell["ref_group"],
        )

    abst_rate = float(np.mean(cell["abstain"])) if cell["abstain"] is not None else None
    cov_val = cell["conformal_coverage"]
    if cov_val is None and cell["sets"] is not None:
        cov_val = float(cell["sets"][np.arange(n), y].mean())

    dose_rho = None
    if cell["d_hat"] is not None and cell["dose_k_arr"] is not None:
        dose_rho = _metrics.spearman_rank_corr(cell["d_hat"], cell["dose_k_arr"])

    ci_ece = _safe_ci(
        lambda yt, yp: _metrics.expected_calibration_error(yt, yp, n_bins=N_BINS, debias=True),
        y, p, cell["source_ids"], bootstrap_resamples, bootstrap_alpha, bootstrap_seed,
    )
    ci_brier = _safe_ci(
        _metrics.brier_score,
        y, p, cell["source_ids"], bootstrap_resamples, bootstrap_alpha, bootstrap_seed,
    )

    pilot_verdict = classify_h4_pilot_verdict(
        {"pilot_verdict": cell.get("pilot_verdict"), "pilot_auroc": cell.get("pilot_auroc")}
    )

    return {
        "file": cell["file"],
        "sha256": cell["sha256"],
        "slice_type": cell["slice_type"],
        "backbone": cell["backbone"],
        "regime": cell["regime"],
        "condition": cell["condition"],
        "seed": cell["seed"],
        "calibrator": cell["calibrator"],
        "defense": cell["defense"],
        "paraphraser": cell["paraphraser"],
        "stream_mix": cell["stream_mix"],
        "dose_k": cell["dose_k"],
        "barred_from_raid_ood_claims": bool(cell.get("barred_from_raid_ood_claims", False)),
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": auroc_v,
        "auprc": auprc_v,
        "ece_db": ece_db,
        "brier": brier_dec,
        "aurc": aurc_val,
        "oracle_1pct": oracle_01,
        "oracle_risk_cov08": oracle_cov08["risk"],
        "transferred_tau": tau_json,
        "transferred_1pct": trans_01,
        "transferred_risk_cov08": trans_cov08["risk"] if trans_cov08 is not None else None,
        "group_disparity": group_disp,
        "abstention_rate": abst_rate,
        "conformal_coverage": cov_val,
        "n_eff_ratio": cell["n_eff_ratio"],
        "tv_bound": cell["tv_bound"],
        "unbounded_frac": cell["unbounded_frac"],
        "pilot_auroc": cell["pilot_auroc"],
        "pilot_verdict": pilot_verdict if cell["pilot_auroc"] is not None or cell.get("pilot_verdict") else None,
        "dose_spearman_rho": dose_rho,
        "ci": {"ece_db": ci_ece, "brier": ci_brier},
    }


# ---------------------------------------------------------------------------
# Pre-registered Phase 2 Falsification Gates (P2-F1 .. P2-F7) + Holm-Bonferroni
# ---------------------------------------------------------------------------

def evaluate_phase2_gates(
    summaries: list[dict],
    gate_inputs: dict | None = None,
    holm_alpha: float = HOLM_ALPHA,
) -> tuple[dict, dict]:
    """Evaluate Gates ``P2-F1``..``P2-F7`` with Holm-Bonferroni FWER control.

    Returns ``(gates_dict, holm_summary)``. Any gate whose required experimental
    slices are absent reports ``status: "not_yet_run"`` with explicit missing
    inputs (never fabricated values).
    """
    gi = gate_inputs or {}
    raw_p: dict[str, float] = {}
    for k, v in gi.get("p_values", {}).items():
        if v is not None and np.isfinite(float(v)):
            raw_p[str(k)] = float(v)

    holm = _metrics.holm_bonferroni(raw_p, alpha=holm_alpha) if raw_p else {
        "raw_p": {}, "adjusted_p": {}, "reject": {}, "alpha": float(holm_alpha)
    }

    def p_holm(key: str) -> float | None:
        return holm["adjusted_p"].get(key)

    def p_sig(key: str) -> bool:
        val = p_holm(key)
        return val is not None and val < holm_alpha

    gates: dict[str, dict] = {}

    # --- P2-F1: H1a Scale Replication ---
    f1 = gi.get("P2-F1")
    if f1 is None:
        gates["P2-F1"] = {
            "hypothesis": "H1a (Scale Replication)",
            "status": "not_yet_run",
            "missing": ["clean_best_ece_db", "mbert_para_ece_db", "mbert_para_risk_1pct"],
        }
    else:
        clean_ece = float(f1["clean_best_ece_db"])
        para_ece = float(f1["mbert_para_ece_db"])
        para_risk = float(f1["mbert_para_risk_1pct"])
        clean_risk = float(f1.get("mbert_clean_risk_1pct", 0.0))
        p_key = f1.get("p_key", "P2-F1")
        if para_ece <= 0.06 and para_risk <= 0.08:
            status = "kill"
            reason = "scaling_sufficiency_observed"
        elif clean_ece <= 0.05 and para_ece > clean_ece and para_risk > clean_risk and (p_key not in raw_p or p_sig(p_key)):
            status = "pass"
            reason = "clean_calibrated_and_paraphrase_degradation_confirmed"
        else:
            status = "fail"
            reason = "clean_or_degradation_criterion_not_met"
        gates["P2-F1"] = {
            "hypothesis": "H1a (Scale Replication)",
            "status": status,
            "reason": reason,
            "p_raw": raw_p.get(p_key),
            "p_holm": p_holm(p_key),
            "evidence": f1,
        }

    # --- P2-F2: H1b Authentic kev_fitted ---
    f2 = gi.get("P2-F2")
    if f2 is None:
        gates["P2-F2"] = {
            "hypothesis": "H1b (Authentic PointerHead kev_fitted)",
            "status": "not_yet_run",
            "missing": ["kev_clean_auroc", "kev_clean_ece_db", "kev_ood_tpr_1pct", "mbert_ood_tpr_1pct"],
        }
    else:
        auroc_k = float(f2["kev_clean_auroc"])
        ece_k = float(f2["kev_clean_ece_db"])
        tpr_gap = float(f2["mbert_ood_tpr_1pct"]) - float(f2["kev_ood_tpr_1pct"])
        if tpr_gap > 0.15 or ece_k > 0.05:
            status = "kill"
            reason = "pointer_head_architectural_boundary"
        elif auroc_k >= 0.92 and ece_k <= 0.05 and tpr_gap <= 0.05:
            status = "pass"
            reason = "kev_fitted_passes_all_criteria"
        else:
            status = "fail"
            reason = "kev_fitted_below_target"
        gates["P2-F2"] = {
            "hypothesis": "H1b (Authentic PointerHead kev_fitted)",
            "status": status,
            "reason": reason,
            "ood_tpr_gap": tpr_gap,
            "evidence": f2,
        }

    # --- P2-F3: H2 D-QATS ---
    f3 = gi.get("P2-F3")
    if f3 is None:
        gates["P2-F3"] = {
            "hypothesis": "H2 (D-QATS)",
            "status": "not_yet_run",
            "missing": ["rel_ece_vs_temp", "rel_brier_vs_temp", "rel_ece_vs_static_qats", "dose_spearman_rho"],
        }
    else:
        rel_ece_t = float(f3["rel_ece_vs_temp"])
        rel_brier_t = float(f3["rel_brier_vs_temp"])
        rel_ece_q = float(f3["rel_ece_vs_static_qats"])
        clean_drift = float(f3["clean_ece_drift"])
        rho = float(f3["dose_spearman_rho"])
        mono_ok = bool(f3["monotonic_abstention_k12"])
        p_key = f3.get("p_key", "P2-F3")
        if rho < 0.30 or clean_drift > 0.015 or rel_ece_q < 0.10:
            status = "kill"
            reason = "dqats_kill_criterion_triggered"
        elif rel_ece_t >= 0.30 and rel_brier_t >= 0.30 and rel_ece_q >= 0.10 and mono_ok and (p_key not in raw_p or p_sig(p_key)):
            status = "pass"
            reason = "dqats_passes_all_criteria"
        else:
            status = "fail"
            reason = "dqats_below_pass_threshold"
        gates["P2-F3"] = {
            "hypothesis": "H2 (D-QATS)",
            "status": status,
            "reason": reason,
            "p_raw": raw_p.get(p_key),
            "p_holm": p_holm(p_key),
            "evidence": f3,
        }

    # --- P2-F4: H3a SS-MCP ESL Fairness + Negative Control ---
    f4 = gi.get("P2-F4")
    if f4 is None:
        gates["P2-F4"] = {
            "hypothesis": "H3a (SS-MCP ESL Fairness + Negative Control)",
            "status": "not_yet_run",
            "missing": ["rel_gap_reduction", "beats_length_mcp", "worst_esl_fpr", "neg_ctrl_abstention"],
        }
    else:
        rel_gap = float(f4["rel_gap_reduction"])
        beats_len = bool(f4["beats_length_mcp"])
        worst_esl = float(f4["worst_esl_fpr"])
        ai_tpr_loss = float(f4["clean_ai_tpr_loss"])
        neg_abst = float(f4["neg_ctrl_abstention"])
        neg_fpr = float(f4["neg_ctrl_fpr"])
        ai_abst_esl = float(f4.get("ai_abstention_in_esl_strata", 0.0))
        typo_extra_fn = float(f4.get("typo_extra_fn", 0.0))
        p_key = f4.get("p_key", "P2-F4")
        if ai_abst_esl > 0.70 or worst_esl > 0.030 or typo_extra_fn > 0.15 or neg_abst > 0.15:
            status = "kill"
            reason = "ss_mcp_kill_criterion_triggered"
        elif (
            rel_gap >= 0.50
            and beats_len
            and worst_esl <= 0.025
            and ai_tpr_loss <= 0.10
            and neg_abst <= 0.12
            and neg_fpr <= 0.015
            and (p_key not in raw_p or p_sig(p_key))
        ):
            status = "pass"
            reason = "ss_mcp_passes_fairness_and_negative_control"
        else:
            status = "fail"
            reason = "ss_mcp_below_pass_threshold"
        gates["P2-F4"] = {
            "hypothesis": "H3a (SS-MCP ESL Fairness + Negative Control)",
            "status": status,
            "reason": reason,
            "p_raw": raw_p.get(p_key),
            "p_holm": p_holm(p_key),
            "evidence": f4,
        }

    # --- P2-F5: H3b PS-WCP / Composed SS-WCP ---
    f5 = gi.get("P2-F5")
    if f5 is None:
        gates["P2-F5"] = {
            "hypothesis": "H3b (PS-WCP / Composed SS-WCP Shift Coverage)",
            "status": "not_yet_run",
            "missing": ["cov_pure_100", "cov_mixed_30", "cov_mixed_10", "min_n_eff_ratio", "rel_aurc_vs_mahalanobis"],
        }
    else:
        covs = [float(f5["cov_pure_100"]), float(f5["cov_mixed_30"]), float(f5["cov_mixed_10"])]
        min_ess = float(f5["min_n_eff_ratio"])
        rel_aurc = float(f5["rel_aurc_vs_mahalanobis"])
        p_key = f5.get("p_key", "P2-F5")
        if min_ess < 0.10 or rel_aurc <= 0.0:
            status = "kill"
            reason = "ps_wcp_ess_or_mahalanobis_kill"
        elif all(0.87 <= c <= 0.95 for c in covs) and min_ess >= 0.15 and rel_aurc >= 0.15 and (p_key not in raw_p or p_sig(p_key)):
            status = "pass"
            reason = "ps_wcp_passes_shift_coverage_and_aurc"
        else:
            status = "fail"
            reason = "ps_wcp_below_pass_threshold"
        gates["P2-F5"] = {
            "hypothesis": "H3b (PS-WCP / Composed SS-WCP Shift Coverage)",
            "status": status,
            "reason": reason,
            "p_raw": raw_p.get(p_key),
            "p_holm": p_holm(p_key),
            "evidence": f5,
        }

    # --- P2-F6: H4 Manifold Contraction (Early-Kill Gated) ---
    f6 = gi.get("P2-F6")
    if f6 is None:
        gates["P2-F6"] = {
            "hypothesis": "H4 (Manifold Contraction Physics Booster)",
            "status": "not_yet_run",
            "pilot_verdict": "NOT_RUN",
            "missing": ["pilot_auroc", "rel_esl_fpr_reduction", "rel_k2_ece_reduction", "abs_k2_ece_gain"],
        }
    else:
        pilot_auc = float(f6["pilot_auroc"])
        pilot_verdict = classify_h4_pilot_verdict(f6)
        rel_esl = float(f6.get("rel_esl_fpr_reduction", 0.0))
        rel_k2 = float(f6.get("rel_k2_ece_reduction", 0.0))
        abs_k2 = float(f6.get("abs_k2_ece_gain", 0.0))
        p_key = f6.get("p_key", "P2-F6")
        if pilot_verdict == "PILOT_KILL" or pilot_auc < 0.60:
            status = "kill"
            pilot_verdict = "PILOT_KILL"
            reason = "early_kill_pilot_auroc_below_0.60"
        elif rel_esl < 0.15 or abs_k2 < 0.015:
            status = "kill"
            reason = "latency_unjustified_kill"
        elif rel_esl >= 0.35 and rel_k2 >= 0.25 and (p_key not in raw_p or p_sig(p_key)):
            status = "pass"
            reason = "h4_passes_pilot_and_full_criteria"
        else:
            status = "fail"
            reason = "h4_below_pass_threshold"
        gates["P2-F6"] = {
            "hypothesis": "H4 (Manifold Contraction Physics Booster)",
            "status": status,
            "pilot_verdict": pilot_verdict,
            "reason": reason,
            "p_raw": raw_p.get(p_key),
            "p_holm": p_holm(p_key),
            "evidence": f6,
        }

    # --- P2-F7: Engineering & Phase 1 Preservation Gate ---
    f7 = gi.get("P2-F7")
    if f7 is None:
        gates["P2-F7"] = {
            "hypothesis": "Engineering & Phase 1 Preservation Gate",
            "status": "not_yet_run",
            "missing": ["phase1_frozen_clean", "pytest_passed", "pure_numpy_core"],
        }
    else:
        checks = [
            bool(f7.get("phase1_frozen_clean", False)),
            bool(f7.get("pytest_passed", False)),
            bool(f7.get("pure_numpy_core", False)),
            bool(f7.get("storage_hygiene_ok", True)),
        ]
        gates["P2-F7"] = {
            "hypothesis": "Engineering & Phase 1 Preservation Gate",
            "status": "pass" if all(checks) else "fail",
            "reason": "all_engineering_checks_passed" if all(checks) else "engineering_check_failed",
            "evidence": f7,
        }

    return gates, holm


# ---------------------------------------------------------------------------
# Standalone parsec-report-v2 table renderers (cell-list format)
# ---------------------------------------------------------------------------

def _is_raid_ood_condition(condition: str) -> bool:
    cl = str(condition).lower()
    if "mage" in cl or "esl" in cl or "olmo" in cl or "mistral" in cl:
        return False
    return any(tok in cl for tok in _RAID_OOD_CONDITION_TOKENS)


def _table_main_cell_rows(cells: list[dict]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "backbone", "raid_barred", "regime", "condition", "calibrator", "seed", "n",
        "AUROC", "AUPRC", "ECE_db [95pct CI]", "Brier",
        "trans_risk_at_1pct", "trans_TPR_at_1pct", "oracle_risk_at_1pct", "AURC",
    ]
    rows: list[list[str]] = []
    for c in cells:
        barred = bool(c.get("barred_from_raid_ood_claims", False)) or is_barred_from_raid_ood(c.get("backbone", ""))
        block_ood = barred and _is_raid_ood_condition(c.get("condition", ""))
        tr = c["transferred_1pct"] or {}
        rows.append([
            c["backbone"],
            "YES (RAID-trained)" if barred else "no",
            c["regime"],
            c["condition"],
            c["calibrator"],
            f"seed{c['seed']}",
            str(c["n"]),
            "BARRED" if block_ood else _fmt(c["auroc"]),
            "BARRED" if block_ood else _fmt(c["auprc"]),
            "BARRED" if block_ood else _fmt_ci(c["ci"]["ece_db"]),
            "BARRED" if block_ood else _fmt(c["brier"]["brier"]),
            "BARRED" if block_ood else _fmt(tr.get("risk")),
            "BARRED" if block_ood else _fmt(tr.get("tpr")),
            "BARRED" if block_ood else _fmt(c["oracle_1pct"]["risk"]),
            "BARRED" if block_ood else _fmt(c["aurc"]),
        ])
    return headers, rows


def _render_table_main(cells: list[dict], unicode_cells: list[dict] | None = None) -> str:
    headers, rows = _table_main_cell_rows(cells)
    parts = [
        "# Table Main — PARSEC Phase 2 Backbone & Calibration Results",
        "",
        "> **RAID Contamination Bar:** Detectors flagged `barred_from_raid_ood_claims=True` "
        "(e.g., `desklib`) are barred from RAID OOD claims and evaluated OOD only on unseen "
        "paraphrasers, ESL, and MAGE.",
        "",
        _markdown_table(headers, rows) if rows else "_No `main` cells present yet (`not_yet_run`)._",
    ]
    uni = unicode_cells or []
    if uni:
        u_headers = [
            "backbone", "condition", "seed", "n",
            "NFKC_AUROC", "NFKC_ECE_db", "NFKC_Brier", "NFKC_TPR_at_1pct",
        ]
        u_rows = []
        for c in uni:
            tr = c["transferred_1pct"] or {}
            u_rows.append([
                c["backbone"], c["condition"], f"seed{c['seed']}", str(c["n"]),
                _fmt(c["auroc"]), _fmt(c["ece_db"]), _fmt(c["brier"]["brier"]),
                _fmt(tr.get("tpr")),
            ])
        parts.extend([
            "",
            "## Inference-NFKC Unicode Normalization Audit (eval_unicode_norm)",
            "",
            _markdown_table(u_headers, u_rows),
        ])
    return "\n".join(parts) + "\n"


def _table_esl_cell_rows(esl_cells: list[dict], neg_cells: list[dict]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "slice", "backbone", "defense", "condition", "seed", "n_neg",
        "worst_group", "worst_FPR", "best_FPR", "max_min_gap", "ref_gap", "abst_rate",
    ]
    rows: list[list[str]] = []
    for c in esl_cells + neg_cells:
        gd = c["group_disparity"] or {}
        rows.append([
            c["slice_type"], c["backbone"], c["defense"], c["condition"],
            f"seed{c['seed']}", str(c["n_neg"]),
            str(gd.get("worst_group", "n/a")),
            _fmt(gd.get("worst_fpr")),
            _fmt(gd.get("best_fpr")),
            _fmt(gd.get("max_min_gap")),
            _fmt(gd.get("ref_gap")),
            _fmt(c["abstention_rate"]),
        ])
    return headers, rows


def _render_table_esl(esl_cells: list[dict], neg_cells: list[dict]) -> str:
    headers, rows = _table_esl_cell_rows(esl_cells, neg_cells)
    body = _markdown_table(headers, rows) if rows else "_No `esl` / `negative_control` cells present yet (`not_yet_run`)._"
    return "# Table ESL — Subgroup Fairness & Native-Academic Negative Control\n\n" + body + "\n"


def _table_survival_cell_rows(cells: list[dict]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "backbone", "paraphraser", "calibrator", "dose_k", "seed", "n",
        "ECE_db", "Brier", "risk_cov1.0", "risk_cov0.8", "dose_rho",
    ]
    rows: list[list[str]] = []
    for c in cells:
        tr = c["transferred_1pct"] or {}
        risk10 = tr.get("risk") if tr else c["oracle_1pct"]["risk"]
        risk08 = c["transferred_risk_cov08"] if c["transferred_risk_cov08"] is not None else c["oracle_risk_cov08"]
        rows.append([
            c["backbone"], c["paraphraser"], c["calibrator"],
            "all" if c["dose_k"] is None else str(c["dose_k"]),
            f"seed{c['seed']}", str(c["n"]),
            _fmt(c["ece_db"]), _fmt(c["brier"]["brier"]),
            _fmt(risk10), _fmt(risk08), _fmt(c["dose_spearman_rho"]),
        ])
    return headers, rows


def _render_table_survival(cells: list[dict]) -> str:
    headers, rows = _table_survival_cell_rows(cells)
    body = _markdown_table(headers, rows) if rows else "_No `survival` cells present yet (`not_yet_run`)._"
    return "# Table Survival — Bidirectional Multi-Dose Paraphrase Calibration (k=0..4)\n\n" + body + "\n"


def _table_defenses_cell_rows(cells: list[dict]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "backbone", "defense", "condition", "stream_mix", "seed", "n",
        "coverage", "abst_rate", "n_eff_ratio", "tv_bound", "unbounded_frac", "AURC",
    ]
    rows: list[list[str]] = []
    for c in cells:
        rows.append([
            c["backbone"], c["defense"], c["condition"], c["stream_mix"],
            f"seed{c['seed']}", str(c["n"]),
            _fmt(c["conformal_coverage"]), _fmt(c["abstention_rate"]),
            _fmt(c["n_eff_ratio"]), _fmt(c["tv_bound"]),
            _fmt(c["unbounded_frac"]), _fmt(c["aurc"]),
        ])
    return headers, rows


def _gate_table_rows(gates: dict[str, dict]) -> tuple[list[str], list[list[str]]]:
    headers = ["Gate", "Hypothesis", "Status", "Pilot_Verdict", "Reason", "p_raw", "p_holm"]
    rows: list[list[str]] = []
    for gkey in [f"P2-F{i}" for i in range(1, 8)]:
        g = gates.get(gkey, {})
        pv = g.get("pilot_verdict")
        rows.append([
            gkey,
            str(g.get("hypothesis", "n/a")),
            str(g.get("status", "not_yet_run")),
            str(pv) if pv else "n/a",
            str(g.get("reason", ", ".join(g.get("missing", [])))),
            _fmt(g.get("p_raw")),
            _fmt(g.get("p_holm")),
        ])
    return headers, rows


def _render_table_defenses(cells: list[dict], gates: dict[str, dict] | None = None) -> str:
    headers, rows = _table_defenses_cell_rows(cells)
    parts = [
        "# Table Defenses — Composed SS-WCP & Ablation Diagnostics",
        "",
        _markdown_table(headers, rows) if rows else "_No `defense` cells present yet (`not_yet_run`)._",
    ]
    if gates:
        g_headers, g_rows = _gate_table_rows(gates)
        parts.extend([
            "",
            "## Pre-Registered Falsification Gates (P2-F1 .. P2-F7, Holm-Bonferroni FWER alpha=0.05)",
            "",
            _markdown_table(g_headers, g_rows),
        ])
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# W7 Rich Summary Markdown + CSV Table Builders (shared with w7_run_analysis)
# ---------------------------------------------------------------------------

def render_w7_tables(
    summary: dict[str, Any],
    out_dir: str | Path,
    csv_dir: str | Path | None = None,
) -> dict[str, list[Path]]:
    """Render all 4 GFM-validated Phase 2 Markdown tables and CSV exports.

    Markdown files are written to ``out_dir``:
      - ``table_main.md`` (H1 + ``desklib`` RAID-OOD guard + ``eval_unicode_norm`` raw vs NFKC audit)
      - ``table_esl.md`` (H3a ESL fairness + Native vs ESL vs Human-Edited cohort breakdown)
      - ``table_survival.md`` (H2 multi-dose ``k=0..4`` across calibrators + OOD paraphrasers)
      - ``table_defenses.md`` (H3b mixed streams + H4 velocity ``PILOT_PASS``/``PILOT_KILL`` + Gates ``P2-F1``..``P2-F7``)

    CSV files are written under ``csv_dir`` (default ``<out_dir>/tables/``):
      - ``table_main.csv``
      - ``table_unicode_norm.csv``
      - ``table_esl.csv``
      - ``table_esl_groups.csv``
      - ``table_survival.csv``
      - ``table_defenses.csv``
      - ``table_h4_velocity.csv``
      - ``table_gates.csv``
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tables_csv_dir = Path(csv_dir) if csv_dir is not None else (out_path / "tables")
    tables_csv_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[str, Any] = summary.get("runs", {})
    md_written: list[Path] = []
    csv_written: list[Path] = []

    # --- 1. table_main.md + table_main.csv + table_unicode_norm.csv ---
    main_headers = [
        "Run ID",
        "RAID Barred",
        "Clean ID ECE_db",
        "Clean OOD ECE_db",
        "DIPPER ECE_db",
        "MAGE ECE_db",
        "Clean ID TPR at 1pct",
        "DIPPER TPR at 1pct",
        "MAGE TPR at 1pct",
    ]
    main_rows: list[list[str]] = []
    for rid, rdata in sorted(runs.items()):
        barred = bool(rdata.get("barred_from_raid_ood_claims", False)) or is_barred_from_raid_ood(
            rid, rdata.get("meta")
        )
        st = rdata.get("h1_strata", {})

        def _cell(k: str, field: str, sub: str | None = None, raid_ood: bool = False) -> str:
            if barred and raid_ood:
                return "BARRED"
            if k not in st:
                return "n/a"
            val = (st[k].get(field) or {}).get(sub) if sub else st[k].get(field)
            return _fmt(val)

        main_rows.append([
            f"`{rid}`",
            "YES (RAID-trained)" if barred else "no",
            _cell("eval_clean_id", "ece_db"),
            _cell("eval_clean_ood", "ece_db", raid_ood=True),
            _cell("eval_dipper_paraphrase", "ece_db", raid_ood=True),
            _cell("mage_ood", "ece_db"),
            _cell("eval_clean_id", "transferred_1pct", "tpr"),
            _cell("eval_dipper_paraphrase", "transferred_1pct", "tpr", raid_ood=True),
            _cell("mage_ood", "transferred_1pct", "tpr"),
        ])

    uni_headers = [
        "Run ID",
        "Attack",
        "n_paired",
        "Raw ECE_db",
        "NFKC ECE_db",
        "Delta ECE_db",
        "Raw TPR at 1pct",
        "NFKC TPR at 1pct",
        "Delta TPR at 1pct",
    ]
    uni_rows: list[list[str]] = []
    for rid, rdata in sorted(runs.items()):
        ua = rdata.get("unicode_norm_audit", {})
        if not ua.get("available"):
            continue
        for att in ("homoglyph", "zero_width_space", "combined"):
            rec = ua.get("by_attack", {}).get(att)
            if not rec:
                continue
            uni_rows.append([
                f"`{rid}`",
                att,
                str(rec.get("n_paired", 0)),
                _fmt(rec["raw"]["ece_db"]),
                _fmt(rec["nfkc"]["ece_db"]),
                _fmt(rec["delta_nfkc_minus_raw"]["ece_db"]),
                _fmt(rec["raw"]["transferred_1pct"]["tpr"]),
                _fmt(rec["nfkc"]["transferred_1pct"]["tpr"]),
                _fmt(rec["delta_nfkc_minus_raw"]["tpr_1pct"]),
            ])

    main_md = "\n".join([
        "# PARSEC Phase 2 — Main Evaluation Summary Table",
        "",
        "> **RAID Contamination Bar:** Runs with `barred_from_raid_ood_claims=True` (e.g. `ext_desklib`) "
        "are excluded from RAID OOD headlines and evaluated OOD only on unseen paraphrasers, ESL, and MAGE.",
        "",
        _markdown_table(main_headers, main_rows) if main_rows else "_No runs present._",
        "",
        "## Dual Raw vs. Inference-NFKC Unicode Normalization Audit (eval_unicode_norm, P0-2)",
        "",
        _markdown_table(uni_headers, uni_rows) if uni_rows else "_No `eval_unicode_norm` rows present._",
        "",
    ])
    md_written.append(_write_validated_markdown(out_path / "table_main.md", main_md))
    csv_written.append(write_csv_table(tables_csv_dir / "table_main.csv", main_headers, main_rows))
    csv_written.append(write_csv_table(tables_csv_dir / "table_unicode_norm.csv", uni_headers, uni_rows))

    # --- 2. table_esl.md + table_esl.csv + table_esl_groups.csv ---
    esl_headers = [
        "Run ID",
        "Variant",
        "K_sel",
        "Worst ESL Grp",
        "Worst ESL FPR",
        "Max-Min Gap",
        "Ref Gap",
        "ESL Abstain",
        "NegCtrl Abstain",
        "NegCtrl FPR",
        "Clean AI TPR",
    ]
    esl_rows: list[list[str]] = []
    esl_group_headers = [
        "Run ID",
        "Method",
        "Cohort",
        "n",
        "FPR",
        "FPR_CI_lo",
        "FPR_CI_hi",
        "Abstain_Rate",
    ]
    esl_group_rows: list[list[str]] = []
    for rid, rdata in sorted(runs.items()):
        h3a = rdata.get("h3_conformal", {}).get("h3a_esl_fairness")
        if not h3a:
            continue
        for vname in _CONFORMAL_ABLATION_ORDER:
            v = h3a.get("variants", {}).get(vname)
            if not v:
                continue
            disp = v["esl_disparity"]
            ksel = (v.get("p0_1_guard") or {}).get("selected_k")
            esl_rows.append([
                f"`{rid}`",
                vname,
                str(ksel) if ksel is not None else "len",
                str(v.get("worst_esl_group", "n/a")),
                _fmt(v.get("worst_esl_fpr")),
                _fmt(disp.get("max_min_gap")),
                _fmt(disp.get("ref_gap")),
                _fmt(v.get("esl_abstain_rate")),
                _fmt(v.get("neg_ctrl_abstain_rate")),
                _fmt(v.get("neg_ctrl_fpr")),
                _fmt(v.get("clean_ai_tpr")),
            ])
        cohort_ci = h3a.get("esl_cohort_fpr_ci", {})
        for method_key in ("raw_ts", *_CONFORMAL_ABLATION_ORDER):
            m_rec = cohort_ci.get(method_key)
            if not isinstance(m_rec, dict):
                continue
            for cohort_key in ("native", "esl_raw", "esl_edited"):
                c_rec = m_rec.get(cohort_key)
                if not isinstance(c_rec, dict):
                    continue
                esl_group_rows.append([
                    f"`{rid}`",
                    method_key,
                    cohort_key,
                    str(c_rec.get("n", 0)),
                    _fmt(c_rec.get("point")),
                    _fmt(c_rec.get("lo")),
                    _fmt(c_rec.get("hi")),
                    _fmt(c_rec.get("abstain_rate")),
                ])

    esl_parts = [
        "# PARSEC Phase 2 — ESL Fairness & Native-Academic Negative Control (H3a)",
        "",
        _markdown_table(esl_headers, esl_rows) if esl_rows else "_No ESL slices present._",
    ]
    if esl_group_rows:
        esl_parts.extend([
            "",
            "## Native vs. ESL (Raw) vs. Human-Edited ESL FPR with 95pct Cluster-Bootstrap CIs",
            "",
            _markdown_table(esl_group_headers, esl_group_rows),
        ])
    esl_parts.append("")
    md_written.append(_write_validated_markdown(out_path / "table_esl.md", "\n".join(esl_parts)))
    csv_written.append(write_csv_table(tables_csv_dir / "table_esl.csv", esl_headers, esl_rows))
    csv_written.append(write_csv_table(tables_csv_dir / "table_esl_groups.csv", esl_group_headers, esl_group_rows))

    # --- 3. table_survival.md + table_survival.csv ---
    surv_headers = [
        "Run ID",
        "Calibrator",
        "OOD ECE_db",
        "OOD Brier",
        "k0 ECE",
        "k1 ECE",
        "k2 ECE",
        "k3 ECE",
        "k4 ECE",
        "Risk at cov 1.0",
        "Risk at cov 0.8",
        "Clean ECE",
        "Dose rho",
    ]
    surv_rows: list[list[str]] = []
    for rid, rdata in sorted(runs.items()):
        h2 = rdata.get("h2_survival", {})
        if not h2.get("available"):
            continue
        rho = h2.get("dose_transfer_spearman_rho")
        for cname in _CALIBRATOR_ORDER:
            cd = h2.get("by_calibrator", {}).get(cname)
            if not cd:
                continue
            ov = cd["overall_ood_traj"]
            bk = cd["by_dose_k"]
            surv_rows.append([
                f"`{rid}`",
                cname,
                _fmt(ov["ece_db"]),
                _fmt(ov["brier"]),
                _fmt((bk.get("k0") or {}).get("ece_db")),
                _fmt((bk.get("k1") or {}).get("ece_db")),
                _fmt((bk.get("k2") or {}).get("ece_db")),
                _fmt((bk.get("k3") or {}).get("ece_db")),
                _fmt((bk.get("k4") or {}).get("ece_db")),
                _fmt((ov.get("transferred_1pct") or {}).get("risk")),
                _fmt((ov.get("transferred_1pct_cov80") or {}).get("risk")),
                _fmt(cd.get("clean_id_ece_db")),
                _fmt(rho) if cname == "dqats" else "n/a",
            ])

    surv_md = (
        "# PARSEC Phase 2 — Bidirectional Multi-Dose Survival & D-QATS (H2)\n\n"
        + (_markdown_table(surv_headers, surv_rows) if surv_rows else "_No trajectory slices present._")
        + "\n"
    )
    md_written.append(_write_validated_markdown(out_path / "table_survival.md", surv_md))
    csv_written.append(write_csv_table(tables_csv_dir / "table_survival.csv", surv_headers, surv_rows))

    # --- 4. table_defenses.md + table_defenses.csv + table_h4_velocity.csv + table_gates.csv ---
    def_headers = [
        "Run ID",
        "Stream",
        "Variant",
        "Coverage",
        "Abstain",
        "Set Size",
        "n_eff/n",
        "TV Bound",
        "Unbounded",
        "AURC",
        "Mahal AURC",
        "Rel AURC Gain",
    ]
    def_rows: list[list[str]] = []
    for rid, rdata in sorted(runs.items()):
        h3b = rdata.get("h3_conformal", {}).get("h3b_shift_coverage", {})
        for skey in ("rate_100pct", "rate_30pct", "rate_10pct"):
            sd = h3b.get(skey)
            if not sd:
                continue
            m_aurc = sd.get("mahalanobis_ood_aurc")
            for vname in _CONFORMAL_ABLATION_ORDER:
                v = sd.get("variants", {}).get(vname)
                if not v:
                    continue
                def_rows.append([
                    f"`{rid}`",
                    skey,
                    vname,
                    _fmt(v.get("coverage")),
                    _fmt(v.get("abstain_rate")),
                    _fmt(v.get("mean_set_size")),
                    _fmt(v.get("n_eff_ratio")),
                    _fmt(v.get("tv_bound")),
                    _fmt(v.get("unbounded_frac")),
                    _fmt(v.get("aurc")),
                    _fmt(m_aurc),
                    _fmt(v.get("rel_aurc_vs_mahalanobis")),
                ])

    h4_data = summary.get("h4_velocity") or {}
    h4_verdict = classify_h4_pilot_verdict(h4_data)
    h4_headers = [
        "Available",
        "Pilot_Verdict",
        "Pilot_AUROC",
        "ESL_FPR_Base",
        "ESL_FPR_Vel",
        "Rel_ESL_FPR_Cut",
        "Para_ECE_Base",
        "Para_ECE_Vel",
        "Rel_Para_ECE_Cut",
        "Abs_ECE_Gain",
    ]
    h4_rows = [[
        "yes" if h4_data.get("available") else "no",
        h4_verdict,
        _fmt(h4_data.get("pilot_auroc")),
        _fmt(h4_data.get("esl_fpr_base")),
        _fmt(h4_data.get("esl_fpr_vel")),
        _fmt(h4_data.get("rel_esl_fpr_reduction")),
        _fmt(h4_data.get("para_ece_base")),
        _fmt(h4_data.get("para_ece_vel")),
        _fmt(h4_data.get("rel_k2_ece_reduction")),
        _fmt(h4_data.get("abs_k2_ece_gain")),
    ]]

    gate_headers, gate_rows = _gate_table_rows(summary.get("gates", {}))

    def_md = "\n".join([
        "# PARSEC Phase 2 — Composed SS-WCP Defenses, Mixed Streams & Falsification Gates",
        "",
        "## H3b Shift Coverage & AURC vs. Mahalanobis OOD Gate",
        "",
        _markdown_table(def_headers, def_rows) if def_rows else "_No shift-coverage streams present._",
        "",
        "## H4 Manifold Contraction Velocity Early-Kill & Booster Audit",
        "",
        _markdown_table(h4_headers, h4_rows),
        "",
        "## Pre-Registered Falsification Gates (P2-F1 .. P2-F7, Holm-Bonferroni FWER alpha=0.05)",
        "",
        _markdown_table(gate_headers, gate_rows),
        "",
    ])
    md_written.append(_write_validated_markdown(out_path / "table_defenses.md", def_md))
    csv_written.append(write_csv_table(tables_csv_dir / "table_defenses.csv", def_headers, def_rows))
    csv_written.append(write_csv_table(tables_csv_dir / "table_h4_velocity.csv", h4_headers, h4_rows))
    csv_written.append(write_csv_table(tables_csv_dir / "table_gates.csv", gate_headers, gate_rows))

    return {"markdown": md_written, "csv": csv_written}


def write_phase2_manifest(
    out_dir: str | Path,
    summary_path: str | Path,
    input_paths: Sequence[str | Path],
    markdown_tables: Sequence[str | Path],
    csv_tables: Sequence[str | Path] = (),
    figure_dir: str | Path | None = None,
    figure_names: Sequence[str] = (),
    figures_available: bool = False,
    contract: str = "parsec-phase2-w7-v2",
    manifest_name: str = "manifest_p2.json",
) -> Path:
    """Write a deterministic SHA-256 ``manifest_p2.json`` covering all Phase 2 artifacts."""
    out_path = Path(out_dir)
    sum_path = Path(summary_path)
    fig_path = Path(figure_dir) if figure_dir is not None else (out_path / "figures")

    inputs_map: dict[str, str] = {}
    for p in sorted((Path(x) for x in input_paths), key=lambda x: x.name):
        if p.is_file():
            inputs_map[p.name] = _file_sha256(p)

    tables_map: dict[str, str] = {}
    for t in sorted((Path(x) for x in markdown_tables), key=lambda x: x.name):
        if t.is_file():
            tables_map[t.name] = _file_sha256(t)

    csv_map: dict[str, str] = {}
    for c in sorted((Path(x) for x in csv_tables), key=lambda x: x.as_posix()):
        if c.is_file():
            try:
                rel = c.relative_to(out_path).as_posix()
            except ValueError:
                rel = c.name
            csv_map[rel] = _file_sha256(c)

    figures_map: dict[str, str] = {}
    for fname in sorted(set(figure_names)):
        fp = fig_path / fname
        if fp.is_file():
            figures_map[fname] = _file_sha256(fp)

    manifest_obj = {
        "schema_version": 2,
        "contract": contract,
        "summary_file": sum_path.name,
        "summary_sha256": _file_sha256(sum_path),
        "inputs": inputs_map,
        "tables": tables_map,
        "csv_tables": csv_map,
        "figures": figures_map,
        "figures_status": {
            "available": bool(figures_available),
            "count": int(len(figures_map)),
        },
    }
    return _manifest.write_manifest(manifest_obj, out_path / manifest_name)


# ---------------------------------------------------------------------------
# Standalone parsec-report-v2 report builder & CLI
# ---------------------------------------------------------------------------

def build_phase2_report(
    pred_dir: str | Path,
    out_dir: str | Path,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_alpha: float = BOOTSTRAP_ALPHA,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    gate_inputs: dict | None = None,
) -> dict:
    """Build all deterministic Phase 2 report artifacts, CSVs, and SHA-256 manifests."""
    pred_path = Path(pred_dir)
    out_path = Path(out_dir)
    if not pred_path.is_dir():
        raise Phase2ReportError(f"predictions directory not found: {pred_path}")
    if bootstrap_resamples < 100:
        raise Phase2ReportError(f"bootstrap_resamples must be >= 100, got {bootstrap_resamples}")

    npz_files = sorted(pred_path.rglob("*.npz"), key=lambda p: p.relative_to(pred_path).as_posix())
    if not npz_files:
        raise Phase2ReportError(f"no *.npz prediction files found in {pred_path}")

    loaded = [load_phase2_cell(p) for p in npz_files]
    summaries = [
        _summarize_cell(c, bootstrap_resamples, bootstrap_alpha, bootstrap_seed)
        for c in loaded
    ]
    summaries.sort(key=lambda s: (
        s["slice_type"], s["backbone"], s["regime"], s["condition"],
        s["calibrator"], s["defense"], s["paraphraser"], s["stream_mix"],
        -1 if s["dose_k"] is None else int(s["dose_k"]),
        int(s["seed"]), s["file"],
    ))

    merged_gate_inputs = dict(gate_inputs) if gate_inputs is not None else {}
    gates_file = pred_path / "gates_inputs.json"
    if not merged_gate_inputs and gates_file.is_file():
        try:
            merged_gate_inputs = json.loads(gates_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise Phase2ReportError(f"cannot parse {gates_file.name}: {exc}") from None

    gates, holm = evaluate_phase2_gates(summaries, gate_inputs=merged_gate_inputs)

    by_slice: dict[str, list[dict]] = {s: [] for s in VALID_SLICES}
    for s in summaries:
        by_slice[s["slice_type"]].append(s)

    summary_payload = _json_clean({
        "contract": REPORT_P2_CONTRACT,
        "params": {
            "n_bins": N_BINS,
            "fpr_primary": FPR_PRIMARY,
            "fpr_secondary": FPR_SECONDARY,
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_alpha": float(bootstrap_alpha),
            "bootstrap_seed": int(bootstrap_seed),
            "holm_alpha": HOLM_ALPHA,
        },
        "counts": {
            "total_cells": len(summaries),
            **{k: len(v) for k, v in by_slice.items()},
        },
        "cells": summaries,
        "holm_bonferroni": holm,
        "gates": gates,
    })

    out_path.mkdir(parents=True, exist_ok=True)
    tables_csv_dir = out_path / "tables"
    tables_csv_dir.mkdir(parents=True, exist_ok=True)

    md_artifacts: dict[str, str] = {
        "table_main.md": _render_table_main(by_slice["main"], by_slice["eval_unicode_norm"]),
        "table_esl.md": _render_table_esl(by_slice["esl"], by_slice["negative_control"]),
        "table_survival.md": _render_table_survival(by_slice["survival"]),
        "table_defenses.md": _render_table_defenses(by_slice["defense"], gates=gates),
    }

    summary_dest = out_path / "summary_p2.json"
    summary_dest.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    md_paths: list[Path] = []
    for name, content in sorted(md_artifacts.items()):
        md_paths.append(_write_validated_markdown(out_path / name, content))

    # Write deterministic CSV exports under <out_dir>/tables/
    csv_specs = [
        ("table_main.csv", *_table_main_cell_rows(by_slice["main"])),
        ("table_esl.csv", *_table_esl_cell_rows(by_slice["esl"], by_slice["negative_control"])),
        ("table_survival.csv", *_table_survival_cell_rows(by_slice["survival"])),
        ("table_defenses.csv", *_table_defenses_cell_rows(by_slice["defense"])),
        ("table_gates.csv", *_gate_table_rows(gates)),
    ]
    csv_paths = [
        write_csv_table(tables_csv_dir / cname, hdrs, rws)
        for cname, hdrs, rws in csv_specs
    ]

    manifest_cells: list[dict] = [
        {
            "source_config": REPORT_P2_CONTRACT,
            "source_split": "output_artifact",
            "attack": summary_dest.name,
            "sha256": _file_sha256(summary_dest),
            "size_bytes": summary_dest.stat().st_size,
        }
    ]
    for dest in md_paths:
        manifest_cells.append({
            "source_config": REPORT_P2_CONTRACT,
            "source_split": "output_artifact",
            "attack": dest.name,
            "sha256": _file_sha256(dest),
            "size_bytes": dest.stat().st_size,
        })
    for cdest in csv_paths:
        rel = cdest.relative_to(out_path).as_posix()
        manifest_cells.append({
            "source_config": REPORT_P2_CONTRACT,
            "source_split": "output_csv_table",
            "attack": rel,
            "sha256": _file_sha256(cdest),
            "size_bytes": cdest.stat().st_size,
        })

    for item in loaded:
        rel = item["path"].relative_to(pred_path).as_posix()
        manifest_cells.append({
            "source_config": REPORT_P2_CONTRACT,
            "source_split": f"input_{item['slice_type']}",
            "attack": rel,
            "sha256": item["sha256"],
            "n": int(item["y_true"].size),
        })

    manifest_obj = _manifest.emit_manifest(
        manifest_cells,
        corpus={"contract": REPORT_P2_CONTRACT, "n_inputs": len(loaded)},
        splits_ref={"bootstrap_seed": int(bootstrap_seed), "holm_alpha": HOLM_ALPHA},
    )
    _manifest.write_manifest(manifest_obj, out_path / "manifest_p2_report.json")
    write_phase2_manifest(
        out_dir=out_path,
        summary_path=summary_dest,
        input_paths=npz_files,
        markdown_tables=md_paths,
        csv_tables=csv_paths,
        contract=REPORT_P2_CONTRACT,
        manifest_name="manifest_p2.json",
    )
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="parsec-report-v2",
        description="Render deterministic PARSEC Phase 2 tables, CSVs, summary JSON, gates, and SHA-256 manifest.",
    )
    ap.add_argument("--predictions", required=True, help="Directory of Phase 2 *.npz prediction files.")
    ap.add_argument("--out", required=True, help="Output directory for Phase 2 report artifacts.")
    ap.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help=f"Bootstrap resamples (default {BOOTSTRAP_RESAMPLES}).",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout summary lines.")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = build_phase2_report(
            args.predictions,
            args.out,
            bootstrap_resamples=args.bootstrap_resamples,
        )
    except (Phase2ReportError, OSError, ValueError) as exc:
        print(f"parsec-report-v2: error: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(
            f"parsec-report-v2: rendered {summary['counts']['total_cells']} cell(s) -> {args.out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
