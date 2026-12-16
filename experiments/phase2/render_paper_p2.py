#!/usr/bin/env python3
"""Deterministic PARSEC Phase 2 manuscript & results renderer.

Reads ``results/phase2/summary_p2.json`` and deterministically populates
``docs/phase2/RESULTS_P2.md`` and ``docs/phase2/paper_v2.md`` from the
templates under ``docs/phase2/templates/``.

Design invariants:
  - Zero fabricated numbers: every empirical Phase 2 figure, table, gate
    verdict, and Holm-Bonferroni p-value comes strictly from ``summary_p2.json``.
  - Pure Python stdlib (no NumPy/PyTorch/pandas/PyYAML dependency).
  - Wall-clock-free & byte-deterministic across repeated invocations.
  - Fails fast (exit 2) if any ``{{...}}`` template token remains unreplaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = REPO_ROOT / "results" / "phase2" / "summary_p2.json"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "phase2"
DEFAULT_TEMPLATES_DIR = REPO_ROOT / "docs" / "phase2" / "templates"

TOKEN_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
_RUN_SEED_RE = re.compile(r"^(?P<model_key>.+)_(?P<regime>clean_fit|para_aug)_s(?P<seed>\d+)$")
RAID_OOD_STRATA: Tuple[str, ...] = ("eval_clean_ood", "eval_dipper_paraphrase", "eval_non_paraphrase")

CONFORMAL_VARIANTS: Tuple[str, ...] = (
    "global_split",
    "length_mcp_2505_05084",
    "ss_mcp_h3a",
    "ps_wcp_h3b",
    "ss_wcp_full",
)

CALIBRATOR_ORDER: Tuple[str, ...] = (
    "global_tscale",
    "platt",
    "dirichlet",
    "isotonic",
    "spline",
    "static_qats",
    "dqats",
)

STREAM_ORDER: Tuple[str, ...] = ("rate_100pct", "rate_30pct", "rate_10pct")

FIGURE_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("FIG1_PATH", ("fig1_esl_fpr_disparity.png", "fig1_calibration_collapse.png", "fig1.png"), "fig1*.png"),
    ("FIG2_PATH", ("fig2_recursive_survival.png", "fig2_survival_curves.png", "fig2.png"), "fig2*.png"),
    ("FIG3_PATH", ("fig3_defense_pareto.png", "fig3_esl_fairness_and_neg_ctrl.png", "fig3.png"), "fig3*.png"),
    ("FIG4_PATH", ("fig4_kev_and_h4_diagnostics.png", "fig4_ss_wcp_mixed_streams.png", "fig4.png"), "fig4*.png"),
)


class RenderError(Exception):
    """Actionable rendering or template-completeness error."""


# ---------------------------------------------------------------------------
# Formatting & GFM table helpers
# ---------------------------------------------------------------------------

def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def fmt_num(val: Any, decimals: int = 4) -> str:
    if not _is_finite_number(val):
        return "n/a"
    return f"{float(val):.{decimals}f}"


def fmt_signed_num(val: Any, decimals: int = 4) -> str:
    if not _is_finite_number(val):
        return "n/a"
    f = float(val)
    if abs(f) < 0.5 * (10.0 ** (-decimals)):
        return f"{0.0:.{decimals}f}"
    return f"{f:+.{decimals}f}"


def fmt_bool(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return "n/a"


def fmt_mean_std(rec: Any, decimals: int = 4) -> str:
    if not isinstance(rec, dict):
        return "n/a"
    mean_v = rec.get("mean")
    std_v = rec.get("std", 0.0)
    if not _is_finite_number(mean_v):
        return "n/a"
    std_f = float(std_v) if _is_finite_number(std_v) else 0.0
    return f"{float(mean_v):.{decimals}f} ± {std_f:.{decimals}f}"


def _is_barred_run(run_id: str, rdata: Optional[Dict[str, Any]] = None) -> bool:
    rd = rdata or {}
    if bool(rd.get("barred_from_raid_ood_claims", False)):
        return True
    meta = rd.get("meta") or {}
    if bool(meta.get("barred_from_raid_ood_claims", False)):
        return True
    rid_l = str(run_id).lower()
    repo_l = str(meta.get("hf_repo", "")).lower()
    return ("desklib" in rid_l) or ("desklib" in repo_l)


def _classify_h4_pilot_verdict(h4: Dict[str, Any], p2_f6: Optional[Dict[str, Any]] = None) -> str:
    for src in (h4, p2_f6 or {}):
        explicit = src.get("pilot_verdict")
        if isinstance(explicit, str) and explicit.strip():
            up = explicit.strip().upper()
            if up in ("PILOT_PASS", "PILOT_KILL", "NOT_RUN"):
                return up
            if up == "KILL":
                return "PILOT_KILL"
            if up == "PASS":
                return "PILOT_PASS"
    pilot_auc = h4.get("pilot_auroc")
    if _is_finite_number(pilot_auc):
        return "PILOT_KILL" if float(pilot_auc) < 0.60 else "PILOT_PASS"
    if bool(h4.get("available", False)):
        return "PILOT_PASS"
    return "NOT_RUN"


def _sanitize_cell(val: Any) -> str:
    text = str(val).replace("\r", " ").replace("\n", " ").strip()
    # Never allow unescaped pipe characters inside GFM table cells
    text = re.sub(r"(?<!\\)\|", r"\\|", text)
    return text


def render_gfm_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    clean_headers = [_sanitize_cell(h) for h in headers]
    clean_rows = [[_sanitize_cell(c) for c in r] for r in rows]
    widths = [max(3, len(h)) for h in clean_headers]
    for r in clean_rows:
        if len(r) != len(clean_headers):
            raise RenderError(
                f"GFM table column mismatch: row has {len(r)} cells, header has {len(clean_headers)}"
            )
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(clean_headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(clean_headers))) + " |",
    ]
    for r in clean_rows:
        lines.append("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(r)) + " |")
    return "\n".join(lines)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_posix(from_dir: Path, target: Path) -> str:
    rel = os.path.relpath(target.resolve(), from_dir.resolve())
    return Path(rel).as_posix()


def _resolve_figure_path(figures_dir: Path, out_dir: Path, preferred: Tuple[str, ...], glob_pat: str) -> str:
    for name in preferred:
        cand = figures_dir / name
        if cand.is_file():
            return _rel_posix(out_dir, cand)
    if figures_dir.is_dir():
        matches = sorted(p for p in figures_dir.glob(glob_pat) if p.is_file())
        if matches:
            return _rel_posix(out_dir, matches[0])
    # Deterministic canonical fallback (matches w7_run_analysis.py naming)
    return _rel_posix(out_dir, figures_dir / preferred[0])


# ---------------------------------------------------------------------------
# Primary-run selection (mirrors experiments/phase2/w7_run_analysis.py)
# ---------------------------------------------------------------------------

def select_primary_run(runs: Dict[str, Any], prefix: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    cands = [
        (rid, r)
        for rid, r in sorted(runs.items())
        if (not _is_barred_run(rid, r)) and rid.startswith(prefix)
    ]
    if not cands:
        return None, None
    clean_cands = [
        (rid, r)
        for rid, r in cands
        if str(r.get("meta", {}).get("regime", "")) == "clean_fit" or "clean_fit" in rid
    ]
    pool = clean_cands or cands
    for rid, r in pool:
        if rid.endswith("_s42") or r.get("meta", {}).get("seed") == 42:
            return rid, r
    return pool[0]


def _get_nested(obj: Any, *keys: str) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


# ---------------------------------------------------------------------------
# Table builders from summary_p2.json
# ---------------------------------------------------------------------------

def build_table_gates(summary: Dict[str, Any]) -> str:
    headers = ["Gate", "Hypothesis", "Status", "Reason", "p_raw", "p_holm"]
    gates = summary.get("gates", {})
    rows: List[List[str]] = []
    for i in range(1, 8):
        gkey = f"P2-F{i}"
        g = gates.get(gkey, {})
        reason = g.get("reason")
        if not reason:
            missing = g.get("missing") or []
            reason = ("missing: " + ", ".join(str(m) for m in missing)) if missing else "not_yet_run"
        rows.append([
            gkey,
            str(g.get("hypothesis", "n/a")),
            str(g.get("status", "not_yet_run")),
            str(reason),
            fmt_num(g.get("p_raw")),
            fmt_num(g.get("p_holm")),
        ])
    return render_gfm_table(headers, rows)


def build_table_holm_all(summary: Dict[str, Any]) -> str:
    headers = ["Confirmatory Test", "Raw p", "Adjusted p (Holm)", "Reject"]
    holm = summary.get("holm_bonferroni", {})
    tests = _get_nested(holm, "all_confirmatory", "tests")
    rows: List[List[str]] = []
    if isinstance(tests, dict) and tests:
        for tname in sorted(tests.keys()):
            rec = tests[tname]
            rows.append([
                f"`{tname}`",
                fmt_num(rec.get("raw_p")),
                fmt_num(rec.get("adjusted_p")),
                fmt_bool(rec.get("reject")),
            ])
    else:
        # Fallback to parsec-report-v2 top-level holm structure or gate_family
        gf = holm.get("gate_family", holm)
        raw_p = gf.get("raw_p") if isinstance(gf, dict) else None
        adj_p = gf.get("adjusted_p") if isinstance(gf, dict) else None
        rej = gf.get("reject") if isinstance(gf, dict) else None
        if isinstance(raw_p, dict) and raw_p:
            for tname in sorted(raw_p.keys()):
                rows.append([
                    f"`{tname}`",
                    fmt_num(raw_p.get(tname)),
                    fmt_num((adj_p or {}).get(tname)),
                    fmt_bool((rej or {}).get(tname)),
                ])
    if not rows:
        return "_No confirmatory Holm-Bonferroni p-values present in `summary_p2.json`._"
    return render_gfm_table(headers, rows)


def _parse_run_group(run_id: str, meta: Dict[str, Any]) -> Tuple[str, str, str, Optional[int]]:
    mk = str(meta.get("model_key") or "").strip()
    reg = str(meta.get("regime") or "").strip()
    seed_raw = meta.get("seed")
    seed: Optional[int] = int(seed_raw) if isinstance(seed_raw, int) and not isinstance(seed_raw, bool) else None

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
    finite = [float(v) for v in values if _is_finite_number(v)]
    if not finite:
        return None
    n = len(finite)
    mean_v = sum(finite) / n
    if n >= 2:
        var_v = sum((x - mean_v) ** 2 for x in finite) / (n - 1)
        std_v = math.sqrt(max(0.0, var_v))
    else:
        std_v = 0.0
    return {
        "n": n,
        "mean": mean_v,
        "std": std_v,
        "min": min(finite),
        "max": max(finite),
    }


def compute_seed_aggregates(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``summary['seed_aggregates']`` if present, else compute pure-stdlib multi-seed aggregates."""
    existing = summary.get("seed_aggregates")
    if isinstance(existing, dict) and existing:
        return existing

    runs = summary.get("runs") or {}
    grouped: Dict[str, List[Tuple[str, Dict[str, Any], str, str, Optional[int]]]] = {}
    for rid, rdata in sorted(runs.items()):
        gkey, mk, reg, seed = _parse_run_group(rid, rdata.get("meta") or {})
        grouped.setdefault(gkey, []).append((rid, rdata, mk, reg, seed))

    aggregates: Dict[str, Any] = {}
    for gkey in sorted(grouped.keys()):
        members = grouped[gkey]
        mk = members[0][2]
        reg = members[0][3]
        barred = any(_is_barred_run(m[0], m[1]) for m in members)
        seeds = sorted({int(m[4]) for m in members if m[4] is not None})
        run_ids = sorted(m[0] for m in members)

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

        h2_entries = [r["h2_survival"] for _, r, _, _, _ in members if (r.get("h2_survival") or {}).get("available")]
        h2_agg: Optional[Dict[str, Any]] = None
        if h2_entries:
            h2_agg = {
                "dqats_ood_ece_db": _agg_scalar(
                    [_get_nested(e, "by_calibrator", "dqats", "overall_ood_traj", "ece_db") for e in h2_entries]
                ),
                "dqats_ood_brier": _agg_scalar(
                    [_get_nested(e, "by_calibrator", "dqats", "overall_ood_traj", "brier") for e in h2_entries]
                ),
                "tscale_ood_ece_db": _agg_scalar(
                    [_get_nested(e, "by_calibrator", "global_tscale", "overall_ood_traj", "ece_db") for e in h2_entries]
                ),
                "dose_transfer_spearman_rho": _agg_scalar([e.get("dose_transfer_spearman_rho") for e in h2_entries]),
                "rel_ece_vs_temp": _agg_scalar([e.get("rel_ece_vs_temp") for e in h2_entries]),
                "clean_ece_drift": _agg_scalar([e.get("clean_ece_drift") for e in h2_entries]),
            }

        h3a_entries = [
            _get_nested(r, "h3_conformal", "h3a_esl_fairness")
            for _, r, _, _, _ in members
            if _get_nested(r, "h3_conformal", "h3a_esl_fairness")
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
            }

        h3b_entries = [
            _get_nested(r, "h3_conformal", "h3b_shift_coverage", "rate_100pct")
            for _, r, _, _, _ in members
            if _get_nested(r, "h3_conformal", "h3b_shift_coverage", "rate_100pct")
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
            "n_seeds": len(run_ids),
            "run_ids": run_ids,
            "barred_from_raid_ood_claims": barred,
            "h1_strata": h1_agg,
            "h2_dqats": h2_agg,
            "h3a_ss_mcp": h3a_agg,
            "h3b_ss_wcp_100pct": h3b_agg,
        }
    return aggregates


def build_table_seed_aggregates(summary: Dict[str, Any]) -> str:
    headers = [
        "Model Group",
        "Seeds",
        "RAID Barred?",
        "Clean ID ECE_db (mean ± std)",
        "Clean OOD ECE_db (mean ± std)",
        "DIPPER ECE_db (mean ± std)",
        "MAGE ECE_db (mean ± std)",
        "D-QATS OOD ECE (mean ± std)",
        "SS-MCP Worst ESL FPR (mean ± std)",
        "SS-WCP Cov 100% (mean ± std)",
    ]
    aggs = compute_seed_aggregates(summary)
    rows: List[List[str]] = []
    for gkey, gdata in sorted(aggs.items()):
        barred = bool(gdata.get("barred_from_raid_ood_claims", False)) or ("desklib" in gkey.lower())
        seeds = gdata.get("seeds") or []
        n_seeds = int(gdata.get("n_seeds", len(gdata.get("run_ids") or []) or 1))
        seeds_cell = f"{n_seeds} ({','.join(str(s) for s in seeds)})" if seeds else str(n_seeds)
        h1 = gdata.get("h1_strata") or {}

        def _h1_cell(sname: str, raid_ood: bool = False) -> str:
            st_rec = h1.get(sname)
            if barred and raid_ood:
                return "BARRED"
            if isinstance(st_rec, dict) and st_rec.get("excluded_from_raid_ood_claims"):
                return "BARRED"
            if not isinstance(st_rec, dict):
                return "n/a"
            return fmt_mean_std(st_rec.get("ece_db"))

        rows.append([
            f"`{gkey}`",
            seeds_cell,
            "YES (RAID-trained)" if barred else "no",
            _h1_cell("eval_clean_id"),
            _h1_cell("eval_clean_ood", raid_ood=True),
            _h1_cell("eval_dipper_paraphrase", raid_ood=True),
            _h1_cell("mage_ood"),
            fmt_mean_std(_get_nested(gdata, "h2_dqats", "dqats_ood_ece_db")),
            fmt_mean_std(_get_nested(gdata, "h3a_ss_mcp", "ss_mcp_worst_esl_fpr")),
            fmt_mean_std(_get_nested(gdata, "h3b_ss_wcp_100pct", "ss_wcp_coverage_100pct")),
        ])
    if not rows:
        return "_No multi-seed groups present in `summary_p2.json`._"
    return render_gfm_table(headers, rows)


def build_table_main(summary: Dict[str, Any]) -> str:
    headers = [
        "Run ID",
        "RAID Barred?",
        "Clean ID ECE_db",
        "Clean OOD ECE_db",
        "DIPPER ECE_db",
        "MAGE ECE_db",
        "Clean ID TPR@1%",
        "DIPPER TPR@1%",
        "MAGE TPR@1%",
    ]
    runs = summary.get("runs", {})
    rows: List[List[str]] = []
    for rid, rdata in sorted(runs.items()):
        barred = _is_barred_run(rid, rdata)
        st = rdata.get("h1_strata", {})

        def _cell(k: str, field: str, sub: Optional[str] = None, raid_ood: bool = False) -> str:
            if barred and raid_ood:
                return "BARRED"
            if k not in st:
                return "n/a"
            val = _get_nested(st[k], field, sub) if sub else st[k].get(field)
            return fmt_num(val)

        rows.append([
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
    if not rows:
        return "_No backbone runs present in `summary_p2.json`._"
    return render_gfm_table(headers, rows)


def build_table_unicode_audit(summary: Dict[str, Any]) -> str:
    headers = [
        "Run ID",
        "Attack",
        "Raw ECE_db",
        "NFKC ECE_db",
        "Delta ECE_db",
        "Raw TPR@1%",
        "NFKC TPR@1%",
        "Delta TPR@1%",
    ]
    runs = summary.get("runs", {})
    rows: List[List[str]] = []
    for rid, rdata in sorted(runs.items()):
        ua = rdata.get("unicode_norm_audit", {})
        if not ua.get("available"):
            continue
        by_att = ua.get("by_attack", {})
        for att in ("homoglyph", "zero_width_space", "combined"):
            rec = by_att.get(att)
            if not rec:
                continue
            rows.append([
                f"`{rid}`",
                att,
                fmt_num(_get_nested(rec, "raw", "ece_db")),
                fmt_num(_get_nested(rec, "nfkc", "ece_db")),
                fmt_num(_get_nested(rec, "delta_nfkc_minus_raw", "ece_db")),
                fmt_num(_get_nested(rec, "raw", "transferred_1pct", "tpr")),
                fmt_num(_get_nested(rec, "nfkc", "transferred_1pct", "tpr")),
                fmt_num(_get_nested(rec, "delta_nfkc_minus_raw", "tpr_1pct")),
            ])
    if not rows:
        return "_No `eval_unicode_norm` rows present in `summary_p2.json`._"
    return render_gfm_table(headers, rows)


def build_table_survival(summary: Dict[str, Any]) -> str:
    headers = [
        "Run ID",
        "Calibrator",
        "OOD ECE_db",
        "OOD Brier",
        "k0 ECE",
        "k1 ECE",
        "k2 ECE",
        "k3 ECE",
        "k4 ECE",
        "Risk@1.0",
        "Risk@0.8",
        "Clean ECE",
        "Dose rho",
    ]
    runs = summary.get("runs", {})
    rows: List[List[str]] = []
    for rid, rdata in sorted(runs.items()):
        h2 = rdata.get("h2_survival", {})
        if not h2.get("available"):
            continue
        rho = h2.get("dose_transfer_spearman_rho")
        by_cal = h2.get("by_calibrator", {})
        for cname in CALIBRATOR_ORDER:
            cd = by_cal.get(cname)
            if not cd:
                continue
            ov = cd.get("overall_ood_traj", {})
            bk = cd.get("by_dose_k", {})
            rows.append([
                f"`{rid}`",
                cname,
                fmt_num(ov.get("ece_db")),
                fmt_num(ov.get("brier")),
                fmt_num(_get_nested(bk, "k0", "ece_db")),
                fmt_num(_get_nested(bk, "k1", "ece_db")),
                fmt_num(_get_nested(bk, "k2", "ece_db")),
                fmt_num(_get_nested(bk, "k3", "ece_db")),
                fmt_num(_get_nested(bk, "k4", "ece_db")),
                fmt_num(_get_nested(ov, "transferred_1pct", "risk")),
                fmt_num(_get_nested(ov, "transferred_1pct_cov80", "risk")),
                fmt_num(cd.get("clean_id_ece_db")),
                fmt_num(rho) if cname == "dqats" else "n/a",
            ])
    if not rows:
        return "_No multi-dose trajectory slices present in `summary_p2.json`._"
    return render_gfm_table(headers, rows)


def build_table_esl(summary: Dict[str, Any]) -> str:
    headers = [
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
    runs = summary.get("runs", {})
    rows: List[List[str]] = []
    for rid, rdata in sorted(runs.items()):
        h3a = _get_nested(rdata, "h3_conformal", "h3a_esl_fairness")
        if not h3a:
            continue
        variants = h3a.get("variants", {})
        for vname in CONFORMAL_VARIANTS:
            v = variants.get(vname)
            if not v:
                continue
            disp = v.get("esl_disparity", {})
            ksel = _get_nested(v, "p0_1_guard", "selected_k")
            rows.append([
                f"`{rid}`",
                vname,
                str(ksel) if ksel is not None else "len",
                str(v.get("worst_esl_group", "n/a")),
                fmt_num(v.get("worst_esl_fpr")),
                fmt_num(disp.get("max_min_gap")),
                fmt_num(disp.get("ref_gap")),
                fmt_num(v.get("esl_abstain_rate")),
                fmt_num(v.get("neg_ctrl_abstain_rate")),
                fmt_num(v.get("neg_ctrl_fpr")),
                fmt_num(v.get("clean_ai_tpr")),
            ])
    if not rows:
        return "_No ESL fairness slices present in `summary_p2.json`._"
    return render_gfm_table(headers, rows)


def build_table_defenses(summary: Dict[str, Any]) -> str:
    headers = [
        "Run ID",
        "Stream",
        "Variant",
        "Coverage",
        "Abstain",
        "Set Size",
        "n_eff/n",
        "Weight TV Diag",
        "Unbounded",
        "AURC",
        "Mahal AURC",
        "Rel AURC Gain",
    ]
    runs = summary.get("runs", {})
    rows: List[List[str]] = []
    for rid, rdata in sorted(runs.items()):
        h3b = _get_nested(rdata, "h3_conformal", "h3b_shift_coverage")
        if not isinstance(h3b, dict):
            continue
        for skey in STREAM_ORDER:
            sd = h3b.get(skey)
            if not sd:
                continue
            m_aurc = sd.get("mahalanobis_ood_aurc")
            variants = sd.get("variants", {})
            for vname in CONFORMAL_VARIANTS:
                v = variants.get(vname)
                if not v:
                    continue
                rows.append([
                    f"`{rid}`",
                    skey,
                    vname,
                    fmt_num(v.get("coverage")),
                    fmt_num(v.get("abstain_rate")),
                    fmt_num(v.get("mean_set_size")),
                    fmt_num(v.get("n_eff_ratio")),
                    fmt_num(v.get("tv_bound")),
                    fmt_num(v.get("unbounded_frac")),
                    fmt_num(v.get("aurc")),
                    fmt_num(m_aurc),
                    fmt_num(v.get("rel_aurc_vs_mahalanobis")),
                ])
    if not rows:
        return "_No shift-coverage streams present in `summary_p2.json`._"
    return render_gfm_table(headers, rows)


def build_table_h4_velocity(summary: Dict[str, Any]) -> str:
    headers = [
        "Available",
        "Pilot Verdict",
        "Pilot AUROC",
        "ESL FPR Base",
        "ESL FPR Vel",
        "Rel ESL Cut",
        "Para ECE Base",
        "Para ECE Vel",
        "Rel 1-Pass RAID ECE Cut",
        "Abs 1-Pass RAID ECE Gain",
    ]
    h4 = summary.get("h4_velocity") or {}
    p2_f6 = (summary.get("gates") or {}).get("P2-F6") or {}
    row = [
        fmt_bool(bool(h4.get("available", False))),
        _classify_h4_pilot_verdict(h4, p2_f6),
        fmt_num(h4.get("pilot_auroc")),
        fmt_num(h4.get("esl_fpr_base")),
        fmt_num(h4.get("esl_fpr_vel")),
        fmt_num(h4.get("rel_esl_fpr_reduction")),
        fmt_num(h4.get("para_ece_base")),
        fmt_num(h4.get("para_ece_vel")),
        fmt_num(h4.get("rel_k2_ece_reduction")),
        fmt_num(h4.get("abs_k2_ece_gain")),
    ]
    return render_gfm_table(headers, [row])


# ---------------------------------------------------------------------------
# Full token context builder
# ---------------------------------------------------------------------------

def build_template_context(
    summary: Dict[str, Any],
    summary_path: Path,
    out_dir: Path,
    figures_dir: Path,
) -> Dict[str, str]:
    summary_sha = _file_sha256(summary_path)
    runs = summary.get("runs") or {}
    gates = summary.get("gates") or {}
    config = summary.get("config") or summary.get("params") or {}
    contam = summary.get("contamination_guard") or {}

    barred_runs = contam.get("barred_runs")
    if barred_runs is None:
        barred_runs = sorted(rid for rid, r in runs.items() if _is_barred_run(rid, r))
    raid_ood_runs = contam.get("raid_ood_headline_runs")
    if raid_ood_runs is None:
        raid_ood_runs = sorted(rid for rid, r in runs.items() if not _is_barred_run(rid, r))

    barred_str = ", ".join(f"`{r}`" for r in barred_runs) if barred_runs else "none"

    primary_mbert_id, primary_mbert = select_primary_run(runs, "mbert_large")
    if primary_mbert is None and raid_ood_runs:
        primary_mbert_id = raid_ood_runs[0]
        primary_mbert = runs.get(primary_mbert_id)
    primary_kev_id, primary_kev = select_primary_run(runs, "kev_fitted")

    # Gate counts & Holm summary (separate 5-test primary gate family vs pooled per-run diagnostic family)
    statuses = [str((gates.get(f"P2-F{i}") or {}).get("status", "not_yet_run")) for i in range(1, 8)]
    holm = summary.get("holm_bonferroni") or {}
    gate_rej_map = _get_nested(holm, "gate_family", "reject") or {}
    holm_gate_total = len(gate_rej_map) if isinstance(gate_rej_map, dict) else 0
    holm_gate_rejected = sum(1 for v in gate_rej_map.values() if bool(v)) if isinstance(gate_rej_map, dict) else 0

    holm_all_tests = _get_nested(holm, "all_confirmatory", "tests")
    if isinstance(holm_all_tests, dict):
        holm_total = len(holm_all_tests)
        holm_rejected = sum(1 for v in holm_all_tests.values() if bool(v.get("reject")))
    else:
        rej_map = gate_rej_map or holm.get("reject") or {}
        holm_total = len(rej_map) if isinstance(rej_map, dict) else 0
        holm_rejected = sum(1 for v in rej_map.values() if bool(v)) if isinstance(rej_map, dict) else 0

    n_resamples_raw = config.get("n_resamples", config.get("bootstrap_resamples"))
    n_resamples_int = int(n_resamples_raw) if _is_finite_number(n_resamples_raw) and int(n_resamples_raw) > 0 else None
    holm_floor_p_raw = (2.0 / (n_resamples_int + 1)) if n_resamples_int is not None else None
    holm_floor_product = (
        min(1.0, holm_total * holm_floor_p_raw)
        if (holm_floor_p_raw is not None and holm_total > 0)
        else None
    )

    ctx: Dict[str, str] = {
        "SUMMARY_CONTRACT": str(summary.get("contract", "unknown")),
        "SUMMARY_SHA256": summary_sha,
        "SUMMARY_SHA256_SHORT": summary_sha[:16],
        "SUMMARY_REL_PATH": _rel_posix(out_dir, summary_path),
        "N_RUNS_TOTAL": str(len(runs)),
        "N_RUNS_RAID_OOD": str(len(raid_ood_runs)),
        "BARRED_RUNS_LIST": barred_str,
        "PRIMARY_MBERT_RUN_ID": primary_mbert_id or "n/a",
        "PRIMARY_KEV_RUN_ID": primary_kev_id or "n/a",
        "BOOTSTRAP_RESAMPLES": str(config.get("n_resamples", config.get("bootstrap_resamples", "n/a"))),
        "BOOTSTRAP_SEED": str(config.get("bootstrap_seed", "n/a")),
        "ALPHA_FWER": fmt_num(config.get("alpha_fwer", config.get("holm_alpha", 0.05)), decimals=2),
        "STYLE_K_CANDIDATES": str(config.get("style_k_candidates", [4, 6])),
        "MIN_HUMAN_STRATUM_SIZE": str(config.get("min_human_stratum_size", config.get("min_stratum_size", 250))),
        "GATES_PASSED_COUNT": str(sum(1 for s in statuses if s == "pass")),
        "GATES_KILLED_COUNT": str(sum(1 for s in statuses if s == "kill")),
        "GATES_FAILED_COUNT": str(sum(1 for s in statuses if s == "fail")),
        "GATES_PENDING_COUNT": str(sum(1 for s in statuses if s == "not_yet_run")),
        "HOLM_GATE_TESTS_TOTAL": str(holm_gate_total),
        "HOLM_GATE_TESTS_REJECTED": str(holm_gate_rejected),
        "HOLM_TESTS_TOTAL": str(holm_total),
        "HOLM_TESTS_REJECTED": str(holm_rejected),
        "HOLM_FLOOR_P_RAW": fmt_num(holm_floor_p_raw),
        "HOLM_FLOOR_PRODUCT": fmt_num(holm_floor_product),
    }

    # Per-gate tokens
    for i in range(1, 8):
        gkey = f"P2-F{i}"
        g = gates.get(gkey) or {}
        reason = g.get("reason")
        if not reason:
            missing = g.get("missing") or []
            reason = ("missing: " + ", ".join(str(m) for m in missing)) if missing else "not_yet_run"
        ctx[f"GATE_P2_F{i}_STATUS"] = str(g.get("status", "not_yet_run"))
        ctx[f"GATE_P2_F{i}_REASON"] = str(reason)
        ctx[f"GATE_P2_F{i}_P_RAW"] = fmt_num(g.get("p_raw"))
        ctx[f"GATE_P2_F{i}_P_HOLM"] = fmt_num(g.get("p_holm"))

    # H1 metrics
    f1_ev = _get_nested(gates, "P2-F1", "evidence") or {}
    clean_best_ece = f1_ev.get("clean_best_ece_db")
    if not _is_finite_number(clean_best_ece):
        eces = [
            float(_get_nested(runs[rid], "h1_strata", "eval_clean_id", "ece_db"))
            for rid in raid_ood_runs
            if _is_finite_number(_get_nested(runs[rid], "h1_strata", "eval_clean_id", "ece_db"))
        ]
        clean_best_ece = min(eces) if eces else None

    m_st = (primary_mbert or {}).get("h1_strata") or {}
    k_st = (primary_kev or {}).get("h1_strata") or {}
    f2_ev = _get_nested(gates, "P2-F2", "evidence") or {}
    kev_gap = _get_nested(gates, "P2-F2", "ood_tpr_gap")
    if not _is_finite_number(kev_gap):
        mt = _get_nested(m_st, "eval_clean_ood", "transferred_1pct", "tpr")
        kt = _get_nested(k_st, "eval_clean_ood", "transferred_1pct", "tpr")
        if _is_finite_number(mt) and _is_finite_number(kt):
            kev_gap = float(mt) - float(kt)

    m_uni = _get_nested(primary_mbert or {}, "unicode_norm_audit", "by_attack") or {}
    seed_aggs = compute_seed_aggregates(summary)

    ctx.update({
        "H1_CLEAN_BEST_ECE": fmt_num(clean_best_ece),
        "H1_MBERT_CLEAN_ECE": fmt_num(_get_nested(m_st, "eval_clean_id", "ece_db")),
        "H1_MBERT_CLEAN_AUROC": fmt_num(_get_nested(m_st, "eval_clean_id", "auroc")),
        "H1_MBERT_CLEAN_RISK_1PCT": fmt_num(_get_nested(m_st, "eval_clean_id", "transferred_1pct", "risk")),
        "H1_MBERT_CLEAN_TPR_1PCT": fmt_num(_get_nested(m_st, "eval_clean_id", "transferred_1pct", "tpr")),
        "H1_MBERT_OOD_ECE": fmt_num(_get_nested(m_st, "eval_clean_ood", "ece_db")),
        "H1_MBERT_OOD_TPR_1PCT": fmt_num(_get_nested(m_st, "eval_clean_ood", "transferred_1pct", "tpr")),
        "H1_MBERT_PARA_ECE": fmt_num(_get_nested(m_st, "eval_dipper_paraphrase", "ece_db")),
        "H1_MBERT_PARA_RISK_1PCT": fmt_num(_get_nested(m_st, "eval_dipper_paraphrase", "transferred_1pct", "risk")),
        "H1_MBERT_PARA_TPR_1PCT": fmt_num(_get_nested(m_st, "eval_dipper_paraphrase", "transferred_1pct", "tpr")),
        "H1_MBERT_MAGE_ECE": fmt_num(_get_nested(m_st, "mage_ood", "ece_db")),
        "H1_MBERT_MAGE_TPR_1PCT": fmt_num(_get_nested(m_st, "mage_ood", "transferred_1pct", "tpr")),
        "H1_KEV_CLEAN_AUROC": fmt_num(f2_ev.get("kev_clean_auroc", _get_nested(k_st, "eval_clean_id", "auroc"))),
        "H1_KEV_CLEAN_ECE": fmt_num(f2_ev.get("kev_clean_ece_db", _get_nested(k_st, "eval_clean_id", "ece_db"))),
        "H1_KEV_OOD_TPR_1PCT": fmt_num(
            f2_ev.get("kev_ood_tpr_1pct", _get_nested(k_st, "eval_clean_ood", "transferred_1pct", "tpr"))
        ),
        "H1_KEV_OOD_TPR_GAP": fmt_num(kev_gap),
        "H1_KEV_S1337_CLEAN_ECE": fmt_num(_get_nested(runs, "kev_fitted_clean_fit_s1337", "h1_strata", "eval_clean_id", "ece_db")),
        "H1_KEV_S2026_CLEAN_ECE": fmt_num(_get_nested(runs, "kev_fitted_clean_fit_s2026", "h1_strata", "eval_clean_id", "ece_db")),
        "H1_KEV_CLEAN_FIT_ECE_MEAN_STD": fmt_mean_std(_get_nested(seed_aggs, "kev_fitted_clean_fit", "h1_strata", "eval_clean_id", "ece_db")),
        "H1_KEV_PARA_AUG_ECE_MEAN_STD": fmt_mean_std(_get_nested(seed_aggs, "kev_fitted_para_aug", "h1_strata", "eval_clean_id", "ece_db")),
        "H1_UNICODE_PRIMARY_HOMOGLYPH_RAW_TPR": fmt_num(_get_nested(m_uni, "homoglyph", "raw", "transferred_1pct", "tpr")),
        "H1_UNICODE_PRIMARY_HOMOGLYPH_NFKC_TPR": fmt_num(_get_nested(m_uni, "homoglyph", "nfkc", "transferred_1pct", "tpr")),
        "H1_UNICODE_PRIMARY_ZWS_RAW_TPR": fmt_num(_get_nested(m_uni, "zero_width_space", "raw", "transferred_1pct", "tpr")),
        "H1_UNICODE_PRIMARY_ZWS_NFKC_TPR": fmt_num(_get_nested(m_uni, "zero_width_space", "nfkc", "transferred_1pct", "tpr")),
    })

    # H2 metrics
    h2 = (primary_mbert or {}).get("h2_survival") or {}
    h2_cals = h2.get("by_calibrator") or {}
    dq_bk = _get_nested(h2_cals, "dqats", "by_dose_k") or {}
    ts_bk = _get_nested(h2_cals, "global_tscale", "by_dose_k") or {}
    f3_ev = _get_nested(gates, "P2-F3", "evidence") or {}
    ctx.update({
        "H2_DQATS_OOD_ECE": fmt_num(_get_nested(h2_cals, "dqats", "overall_ood_traj", "ece_db")),
        "H2_DQATS_OOD_BRIER": fmt_num(_get_nested(h2_cals, "dqats", "overall_ood_traj", "brier")),
        "H2_TSCALE_OOD_ECE": fmt_num(_get_nested(h2_cals, "global_tscale", "overall_ood_traj", "ece_db")),
        "H2_TSCALE_OOD_BRIER": fmt_num(_get_nested(h2_cals, "global_tscale", "overall_ood_traj", "brier")),
        "H2_SQATS_OOD_ECE": fmt_num(_get_nested(h2_cals, "static_qats", "overall_ood_traj", "ece_db")),
        "H2_PLATT_OOD_ECE": fmt_num(_get_nested(h2_cals, "platt", "overall_ood_traj", "ece_db")),
        "H2_SPLINE_OOD_ECE": fmt_num(_get_nested(h2_cals, "spline", "overall_ood_traj", "ece_db")),
        "H2_ISOTONIC_OOD_ECE": fmt_num(_get_nested(h2_cals, "isotonic", "overall_ood_traj", "ece_db")),
        "H2_REL_ECE_VS_TEMP": fmt_num(f3_ev.get("rel_ece_vs_temp", h2.get("rel_ece_vs_temp"))),
        "H2_REL_BRIER_VS_TEMP": fmt_num(f3_ev.get("rel_brier_vs_temp", h2.get("rel_brier_vs_temp"))),
        "H2_REL_ECE_VS_STATIC_QATS": fmt_num(f3_ev.get("rel_ece_vs_static_qats", h2.get("rel_ece_vs_static_qats"))),
        "H2_CLEAN_ECE_DRIFT": fmt_num(f3_ev.get("clean_ece_drift", h2.get("clean_ece_drift"))),
        "H2_DOSE_SPEARMAN_RHO": fmt_num(f3_ev.get("dose_spearman_rho", h2.get("dose_transfer_spearman_rho"))),
        "H2_MONOTONIC_ABSTENTION_K12": fmt_bool(
            f3_ev.get("monotonic_abstention_k12", h2.get("monotonic_abstention_k12"))
        ),
    })
    for k in range(5):
        ctx[f"H2_DQATS_K{k}_ECE"] = fmt_num(_get_nested(dq_bk, f"k{k}", "ece_db"))
        ctx[f"H2_TSCALE_K{k}_ECE"] = fmt_num(_get_nested(ts_bk, f"k{k}", "ece_db"))

    # H3a metrics
    h3a = _get_nested(primary_mbert or {}, "h3_conformal", "h3a_esl_fairness") or {}
    h3a_v = h3a.get("variants") or {}
    f4_ev = _get_nested(gates, "P2-F4", "evidence") or {}
    sel_k = _get_nested(h3a_v, "ss_mcp_h3a", "p0_1_guard", "selected_k")
    ss_wcp_h3a = h3a_v.get("ss_wcp_full") or h3a_v.get("ps_wcp_h3b") or {}

    def _signed_ref_gap(vdict: Any, ev_key: str) -> Any:
        ev_val = f4_ev.get(ev_key)
        if _is_finite_number(ev_val):
            return float(ev_val)
        if isinstance(vdict, dict):
            w_esl = vdict.get("worst_esl_fpr")
            r_fpr = _get_nested(vdict, "esl_disparity", "ref_fpr")
            if _is_finite_number(w_esl) and _is_finite_number(r_fpr):
                return float(w_esl) - float(r_fpr)
            return _get_nested(vdict, "esl_disparity", "ref_gap")
        return None

    h3a_runs_evaluated = 0
    h3a_k1_runs = 0
    h3a_match_global_runs = 0
    for rdata in runs.values():
        r_h3a_v = _get_nested(rdata, "h3_conformal", "h3a_esl_fairness", "variants") or {}
        ss_v = r_h3a_v.get("ss_mcp_h3a")
        gs_v = r_h3a_v.get("global_split")
        if isinstance(ss_v, dict):
            h3a_runs_evaluated += 1
            if _get_nested(ss_v, "p0_1_guard", "selected_k") == 1:
                h3a_k1_runs += 1
            if isinstance(gs_v, dict):
                sw = ss_v.get("worst_esl_fpr")
                gw = gs_v.get("worst_esl_fpr")
                if _is_finite_number(sw) and _is_finite_number(gw) and abs(float(sw) - float(gw)) <= 1e-12:
                    h3a_match_global_runs += 1

    ctx.update({
        "H3A_SELECTED_K": str(sel_k) if sel_k is not None else "n/a",
        "H3A_RUNS_EVALUATED_COUNT": str(h3a_runs_evaluated),
        "H3A_K1_RUNS_COUNT": str(h3a_k1_runs),
        "H3A_MATCH_GLOBAL_WORST_ESL_COUNT": str(h3a_match_global_runs),
        "H3A_P_COMPARATOR": str(f4_ev.get("p_comparator") or "global_split"),
        "H3A_GLOBAL_WORST_ESL_FPR": fmt_num(_get_nested(h3a_v, "global_split", "worst_esl_fpr")),
        "H3A_LENGTH_MCP_WORST_ESL_FPR": fmt_num(_get_nested(h3a_v, "length_mcp_2505_05084", "worst_esl_fpr")),
        "H3A_LENGTH_MCP_REF_GAP": fmt_num(_get_nested(h3a_v, "length_mcp_2505_05084", "esl_disparity", "ref_gap")),
        "H3A_LENGTH_MCP_SIGNED_REF_GAP": fmt_signed_num(
            _signed_ref_gap(h3a_v.get("length_mcp_2505_05084"), "length_mcp_esl_vs_native_gap_signed")
        ),
        "H3A_LENGTH_MCP_NEG_CTRL_FPR": fmt_num(_get_nested(h3a_v, "length_mcp_2505_05084", "neg_ctrl_fpr")),
        "H3A_SS_MCP_WORST_ESL_FPR": fmt_num(
            f4_ev.get("worst_esl_fpr", _get_nested(h3a_v, "ss_mcp_h3a", "worst_esl_fpr"))
        ),
        "H3A_SS_MCP_WORST_ESL_GROUP": str(_get_nested(h3a_v, "ss_mcp_h3a", "worst_esl_group") or "n/a"),
        "H3A_SS_MCP_REF_GROUP": str(_get_nested(h3a_v, "ss_mcp_h3a", "esl_disparity", "ref_group") or "n/a"),
        "H3A_SS_MCP_REF_FPR": fmt_num(_get_nested(h3a_v, "ss_mcp_h3a", "esl_disparity", "ref_fpr")),
        "H3A_SS_MCP_REF_GAP": fmt_num(_get_nested(h3a_v, "ss_mcp_h3a", "esl_disparity", "ref_gap")),
        "H3A_SS_MCP_SIGNED_REF_GAP": fmt_signed_num(
            _signed_ref_gap(h3a_v.get("ss_mcp_h3a"), "ss_mcp_esl_vs_native_gap_signed")
        ),
        "H3A_LOCNESS_NEG_CTRL_FPR": fmt_num(
            _get_nested(h3a_v, "ss_mcp_h3a", "neg_ctrl_cohorts", "native_locness", "fpr")
        ),
        "H3A_RAID_AP_NEG_CTRL_FPR": fmt_num(
            _get_nested(h3a_v, "ss_mcp_h3a", "neg_ctrl_cohorts", "raid_abstracts_poetry", "fpr")
        ),
        "H3A_REL_GAP_REDUCTION": fmt_num(f4_ev.get("rel_gap_reduction")),
        "H3A_BEATS_LENGTH_MCP": fmt_bool(f4_ev.get("beats_length_mcp")),
        "H3A_CLEAN_AI_TPR_LOSS": fmt_num(f4_ev.get("clean_ai_tpr_loss")),
        "H3A_NEG_CTRL_ABSTENTION": fmt_num(
            f4_ev.get("neg_ctrl_abstention", _get_nested(h3a_v, "ss_mcp_h3a", "neg_ctrl_abstain_rate"))
        ),
        "H3A_NEG_CTRL_FPR": fmt_num(
            f4_ev.get("neg_ctrl_fpr", _get_nested(h3a_v, "ss_mcp_h3a", "neg_ctrl_fpr"))
        ),
        "H3A_TYPO_EXTRA_FN": fmt_num(f4_ev.get("typo_extra_fn", h3a.get("typo_extra_fn"))),
        "H3A_SS_WCP_WORST_ESL_FPR": fmt_num(ss_wcp_h3a.get("worst_esl_fpr")),
        "H3A_SS_WCP_ESL_ABSTENTION": fmt_num(ss_wcp_h3a.get("esl_abstain_rate")),
        "H3A_SS_WCP_ESL_UNBOUNDED": fmt_num(ss_wcp_h3a.get("esl_unbounded_frac")),
        "H3A_SS_WCP_NEG_CTRL_FPR": fmt_num(ss_wcp_h3a.get("neg_ctrl_fpr")),
        "H3A_SS_WCP_NEG_CTRL_ABSTENTION": fmt_num(ss_wcp_h3a.get("neg_ctrl_abstain_rate")),
        "H3A_MBERT_S1337_SS_WCP_ESL_FPR": fmt_num(
            _get_nested(runs, "mbert_large_clean_fit_s1337", "h3_conformal", "h3a_esl_fairness", "variants", "ss_wcp_full", "worst_esl_fpr")
        ),
        "H3A_MBERT_S2026_SS_WCP_ESL_FPR": fmt_num(
            _get_nested(runs, "mbert_large_clean_fit_s2026", "h3_conformal", "h3a_esl_fairness", "variants", "ss_wcp_full", "worst_esl_fpr")
        ),
    })

    # H3b metrics
    h3b = _get_nested(primary_mbert or {}, "h3_conformal", "h3b_shift_coverage") or {}
    f5_ev = _get_nested(gates, "P2-F5", "evidence") or {}
    v100 = _get_nested(h3b, "rate_100pct", "variants", "ss_wcp_full") or {}
    v30 = _get_nested(h3b, "rate_30pct", "variants", "ss_wcp_full") or {}
    v10 = _get_nested(h3b, "rate_10pct", "variants", "ss_wcp_full") or {}
    ctx.update({
        "H3B_COV_PURE_100": fmt_num(f5_ev.get("cov_pure_100", v100.get("coverage"))),
        "H3B_COV_MIXED_30": fmt_num(f5_ev.get("cov_mixed_30", v30.get("coverage"))),
        "H3B_COV_MIXED_10": fmt_num(f5_ev.get("cov_mixed_10", v10.get("coverage"))),
        "H3B_MIN_NEFF_RATIO": fmt_num(f5_ev.get("min_n_eff_ratio", v100.get("n_eff_ratio"))),
        "H3B_TV_BOUND_100": fmt_num(v100.get("tv_bound")),
        "H3B_SS_WCP_AURC_100": fmt_num(v100.get("aurc")),
        "H3B_MAHAL_AURC_100": fmt_num(_get_nested(h3b, "rate_100pct", "mahalanobis_ood_aurc")),
        "H3B_REL_AURC_VS_MAHAL": fmt_num(
            f5_ev.get("rel_aurc_vs_mahalanobis", v100.get("rel_aurc_vs_mahalanobis"))
        ),
    })

    # H4 metrics
    h4 = summary.get("h4_velocity") or {}
    h4_avail = bool(h4.get("available", False))
    h4_verdict = _classify_h4_pilot_verdict(h4, gates.get("P2-F6"))
    if h4_avail:
        n_cal = h4.get("n_calib_vel", "n/a")
        n_ev = h4.get("n_eval_vel", "n/a")
        h4_note = (
            f"Calibrated on source_id-disjoint calib_vel (n={n_cal}) -> eval_vel (n={n_ev}); "
            f"Burst-1 1,000-doc pilot overlaps eval_vel."
        )
    else:
        h4_note = str(h4.get("reason", "H4 velocity archive not present (early-killed or not executed)."))
    ctx.update({
        "H4_AVAILABLE": fmt_bool(h4_avail),
        "H4_PILOT_VERDICT": h4_verdict,
        "H4_STATUS_NOTE": h4_note,
        "H4_PILOT_AUROC": fmt_num(h4.get("pilot_auroc")),
        "H4_ESL_FPR_BASE": fmt_num(h4.get("esl_fpr_base")),
        "H4_ESL_FPR_VEL": fmt_num(h4.get("esl_fpr_vel")),
        "H4_REL_ESL_FPR_REDUCTION": fmt_num(h4.get("rel_esl_fpr_reduction")),
        "H4_PARA_ECE_BASE": fmt_num(h4.get("para_ece_base")),
        "H4_PARA_ECE_VEL": fmt_num(h4.get("para_ece_vel")),
        "H4_REL_K2_ECE_REDUCTION": fmt_num(h4.get("rel_k2_ece_reduction")),
        "H4_ABS_K2_ECE_GAIN": fmt_num(h4.get("abs_k2_ece_gain")),
        "H4_PARA_ECE_PAIRED_DIFF": fmt_signed_num(
            _get_nested(h4, "paired_diff_vel_minus_base_para_ece", "diff_point")
            if _is_finite_number(_get_nested(h4, "paired_diff_vel_minus_base_para_ece", "diff_point"))
            else (
                float(h4["para_ece_vel"]) - float(h4["para_ece_base"])
                if (_is_finite_number(h4.get("para_ece_vel")) and _is_finite_number(h4.get("para_ece_base")))
                else None
            )
        ),
    })

    # P2-F7 sub-check tokens (separating passing core/preservation/test checks from storage hygiene)
    f7_ev = _get_nested(gates, "P2-F7", "evidence") or {}
    storage_limit_bytes = f7_ev.get("storage_limit_bytes")
    storage_limit_mb = (float(storage_limit_bytes) / 1e6) if _is_finite_number(storage_limit_bytes) else 50.0
    tracked_files = f7_ev.get("tracked_results_phase2_files")
    ctx.update({
        "P2_F7_PURE_NUMPY_OK": fmt_bool(f7_ev.get("pure_numpy_core")),
        "P2_F7_PHASE1_CLEAN_OK": fmt_bool(f7_ev.get("phase1_frozen_clean")),
        "P2_F7_PYTEST_OK": fmt_bool(f7_ev.get("pytest_passed")),
        "P2_F7_STORAGE_OK": fmt_bool(f7_ev.get("storage_hygiene_ok")),
        "P2_F7_TRACKED_MB": fmt_num(f7_ev.get("tracked_results_phase2_mb"), decimals=2),
        "P2_F7_TRACKED_FILES": str(int(tracked_files)) if _is_finite_number(tracked_files) else "n/a",
        "P2_F7_STORAGE_LIMIT_MB": fmt_num(storage_limit_mb, decimals=0),
    })

    # Generated GFM tables
    ctx.update({
        "TABLE_GATES": build_table_gates(summary),
        "TABLE_HOLM_ALL": build_table_holm_all(summary),
        "TABLE_SEED_AGGREGATES": build_table_seed_aggregates(summary),
        "TABLE_MAIN": build_table_main(summary),
        "TABLE_UNICODE_AUDIT": build_table_unicode_audit(summary),
        "TABLE_SURVIVAL": build_table_survival(summary),
        "TABLE_ESL": build_table_esl(summary),
        "TABLE_DEFENSES": build_table_defenses(summary),
        "TABLE_H4_VELOCITY": build_table_h4_velocity(summary),
    })

    # Figures
    for token, preferred, glob_pat in FIGURE_SPECS:
        ctx[token] = _resolve_figure_path(figures_dir, out_dir, preferred, glob_pat)

    return ctx


def render_template_text(template_text: str, context: Dict[str, str], template_name: str = "<template>") -> str:
    missing: List[str] = []

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in context:
            missing.append(key)
            return match.group(0)
        return context[key]

    rendered = TOKEN_RE.sub(_replace, template_text)
    if missing:
        uniq = sorted(set(missing))
        raise RenderError(f"{template_name}: missing token(s) in context: {', '.join(uniq)}")

    # Belt-and-suspenders check for any malformed {{...}} sequence
    leftover = re.findall(r"\{\{[^{}]*\}\}", rendered)
    if leftover:
        raise RenderError(f"{template_name}: unresolved template placeholder(s) remain: {leftover[:5]}")
    return rendered


def render_phase2_docs(
    summary_path: Path,
    out_dir: Path,
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    figures_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    if not summary_path.is_file():
        raise RenderError(f"summary JSON not found: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RenderError(f"cannot parse {summary_path}: {exc}") from None
    if not isinstance(summary, dict):
        raise RenderError(f"{summary_path}: top-level JSON must be an object")

    eff_figures_dir = figures_dir if figures_dir is not None else (summary_path.parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = build_template_context(summary, summary_path=summary_path, out_dir=out_dir, figures_dir=eff_figures_dir)

    targets = [
        ("RESULTS_P2.tmpl.md", "RESULTS_P2.md"),
        ("paper_v2.tmpl.md", "paper_v2.md"),
    ]
    written: Dict[str, Path] = {}
    for tmpl_name, out_name in targets:
        tmpl_path = templates_dir / tmpl_name
        if not tmpl_path.is_file():
            raise RenderError(f"template not found: {tmpl_path}")
        tmpl_text = tmpl_path.read_text(encoding="utf-8")
        rendered = render_template_text(tmpl_text, ctx, template_name=tmpl_name)
        dest = out_dir / out_name
        dest.write_text(rendered, encoding="utf-8")
        written[out_name] = dest
    return written


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="render_paper_p2.py",
        description="Deterministically render Phase 2 RESULTS_P2.md and paper_v2.md from summary_p2.json.",
    )
    ap.add_argument(
        "--summary",
        default=str(DEFAULT_SUMMARY),
        help=f"Path to summary_p2.json (default: {DEFAULT_SUMMARY}).",
    )
    ap.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help=f"Output directory for RESULTS_P2.md and paper_v2.md (default: {DEFAULT_OUT_DIR}).",
    )
    ap.add_argument(
        "--templates-dir",
        default=str(DEFAULT_TEMPLATES_DIR),
        help=f"Directory containing *.tmpl.md templates (default: {DEFAULT_TEMPLATES_DIR}).",
    )
    ap.add_argument(
        "--figures-dir",
        default=None,
        help="Optional directory containing Phase 2 PNG figures (defaults to <summary.parent>/figures).",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout status output.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        written = render_phase2_docs(
            summary_path=Path(args.summary),
            out_dir=Path(args.out_dir),
            templates_dir=Path(args.templates_dir),
            figures_dir=Path(args.figures_dir) if args.figures_dir else None,
        )
    except (RenderError, OSError, ValueError) as exc:
        print(f"render_paper_p2: error: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        names = ", ".join(str(p) for _, p in sorted(written.items()))
        print(f"render_paper_p2: rendered {len(written)} document(s) -> {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
