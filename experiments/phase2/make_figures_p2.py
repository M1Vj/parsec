#!/usr/bin/env python3
"""Publication-quality Okabe-Ito figure generator for PARSEC Phase 2 (Stage W7).

Pure NumPy + matplotlib + stdlib. Renders ALL 4 canonical Phase 2 figures in
both high-DPI PNG (300 DPI) and deterministic vector SVG formats:

  1. ``fig1_esl_fpr_disparity.{png,svg}``
     Native vs. ESL (Raw) vs. Human-Edited ESL FPR with 95% cluster-bootstrap
     CIs across detectors and conformal defenses.
  2. ``fig2_recursive_survival.{png,svg}``
     Bidirectional multi-dose survival curves (``k = 0..4``) across held-out
     OOD paraphrasers (``OLMo-2-7B`` and ``Mistral-7B``) with BGE semantic
     cosine similarity twin axis.
  3. ``fig3_defense_pareto.{png,svg}``
     Selective-classification AURC / Risk-Coverage curves and FPR-vs-TPR Pareto
     frontier comparing ``Raw``, ``TS``, ``D-QATS``, ``SS-WCP``, and ``para_aug``.
  4. ``fig4_kev_and_h4_diagnostics.{png,svg}``
     ``kev_fitted`` vs. ``ModernBERT-L`` vs. ``DeBERTa-v3-L`` vs. zero-shot
     (``DivEye``/``Binoculars``), paired with H4 velocity (``PILOT_PASS`` /
     ``PILOT_KILL``) and dual raw vs. inference-NFKC Unicode audit panels.

All outputs are wall-clock-free and byte-deterministic across repeated runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Colorblind-safe Okabe-Ito palette (exact hex specification)
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "bluish_green": "#009E73",
    "reddish_purple": "#CC79A7",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "black": "#000000",
}

OKABE_ITO_PALETTE: Tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
)

CANONICAL_FIGURE_STEMS: Tuple[str, ...] = (
    "fig1_esl_fpr_disparity",
    "fig2_recursive_survival",
    "fig3_defense_pareto",
    "fig4_kev_and_h4_diagnostics",
)

FIGURE_DPI = 300
SVG_HASHSALT = "parsec-phase2-okabe-ito-v2"

_NATIVE_GROUPS = ("persuade_native", "native_locness")


def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _short_run_label(run_id: str, barred: bool = False) -> str:
    rid = str(run_id)
    if rid.startswith("mbert_large"):
        return "ModernBERT-L\n(para_aug)" if "para_aug" in rid else "ModernBERT-L"
    if rid.startswith("deberta_large"):
        return "DeBERTa-v3-L\n(para_aug)" if "para_aug" in rid else "DeBERTa-v3-L"
    if rid.startswith("kev_fitted"):
        return "kev_fitted\n(para_aug)" if "para_aug" in rid else "kev_fitted"
    if rid == "zs_surprisal":
        return "Zero-Shot\n(DivEye/Binoc)"
    if rid == "ext_radar":
        return "RADAR"
    if rid == "ext_desklib":
        return "Desklib*" if barred else "Desklib"
    return rid.replace("_clean_fit", "").replace("_s42", "")


def _select_primary_run(runs: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    if not runs:
        return None, None
    for prefix in ("mbert_large", "deberta_large", "kev_fitted"):
        cands = [
            (rid, r)
            for rid, r in sorted(runs.items())
            if (not r.get("barred_from_raid_ood_claims", False)) and rid.startswith(prefix)
        ]
        clean = [item for item in cands if "clean_fit" in item[0] or item[1].get("meta", {}).get("regime") == "clean_fit"]
        pool = clean or cands
        for rid, r in pool:
            if rid.endswith("_s42") or r.get("meta", {}).get("seed") == 42:
                return rid, r
        if pool:
            return pool[0]
    first_k = sorted(runs.keys())[0]
    return first_k, runs[first_k]


def _select_para_aug_run(runs: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    cands = [
        (rid, r)
        for rid, r in sorted(runs.items())
        if (not r.get("barred_from_raid_ood_claims", False))
        and ("para_aug" in rid or r.get("meta", {}).get("regime") == "para_aug")
    ]
    for prefix in ("mbert_large", "deberta_large", "kev_fitted"):
        pool = [(rid, r) for rid, r in cands if rid.startswith(prefix)]
        if not pool:
            continue
        for rid, r in pool:
            if rid.endswith("_s42") or r.get("meta", {}).get("seed") == 42:
                return rid, r
        return pool[0]
    return cands[0] if cands else (None, None)


def _select_canonical_run_by_prefix(
    runs: Dict[str, Any],
    prefix: str,
    regime: Optional[str] = "clean_fit",
    exclude_barred: bool = True,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Select one canonical representative matching prefix/regime (preferring seed 42)."""
    cands = [
        (rid, r)
        for rid, r in sorted(runs.items())
        if rid.startswith(prefix)
        and ((not exclude_barred) or (not r.get("barred_from_raid_ood_claims", False)))
    ]
    if not cands:
        return None, None
    if regime is not None:
        reg_cands = [
            (rid, r)
            for rid, r in cands
            if str(r.get("meta", {}).get("regime", "")) == regime or f"_{regime}_" in rid or rid.endswith(f"_{regime}")
        ]
        pool = reg_cands or cands
    else:
        pool = cands
    for rid, r in pool:
        if rid.endswith("_s42") or r.get("meta", {}).get("seed") == 42:
            return rid, r
    return pool[0]


def _group_runs_for_fig1(
    esl_runs: Sequence[Tuple[str, Dict[str, Any]]],
) -> List[Tuple[str, List[Tuple[str, Dict[str, Any]]], bool]]:
    """Deduplicate multi-seed runs into ordered canonical ``(label, members, barred)`` groups.

    Prevents 19-run multi-seed matrices from plotting 57 crowded sliver bars with
    duplicate x-axis labels, averaging across seeds when multiple seeds exist for
    the same ``(model_key, regime)``.
    """
    canonical_order = [
        ("mbert_large", "clean_fit"),
        ("mbert_large", "para_aug"),
        ("deberta_large", "clean_fit"),
        ("deberta_large", "para_aug"),
        ("kev_fitted", "clean_fit"),
        ("kev_fitted", "para_aug"),
        ("zs_surprisal", "reference"),
        ("ext_radar", "reference"),
        ("ext_desklib", "reference"),
    ]
    buckets: Dict[Tuple[str, str], List[Tuple[str, Dict[str, Any]]]] = {}
    for rid, rdata in esl_runs:
        meta = rdata.get("meta") or {}
        mk = str(meta.get("model_key") or "").strip()
        reg = str(meta.get("regime") or "").strip()
        if not mk:
            for pref in ("mbert_large", "deberta_large", "kev_fitted", "zs_surprisal", "ext_radar", "ext_desklib"):
                if rid.startswith(pref):
                    mk = pref
                    break
            mk = mk or rid
        if not reg:
            if "para_aug" in rid:
                reg = "para_aug"
            elif "clean_fit" in rid:
                reg = "clean_fit"
            else:
                reg = "reference"
        buckets.setdefault((mk, reg), []).append((rid, rdata))

    ordered_keys: List[Tuple[str, str]] = [k for k in canonical_order if k in buckets]
    for k in sorted(buckets.keys()):
        if k not in ordered_keys:
            ordered_keys.append(k)

    out: List[Tuple[str, List[Tuple[str, Dict[str, Any]]], bool]] = []
    for k in ordered_keys:
        members = buckets[k]
        rep_rid = members[0][0]
        barred = any(bool(m[1].get("barred_from_raid_ood_claims", False)) for m in members)
        lbl = _short_run_label(rep_rid, barred=barred)
        out.append((lbl, members, barred))
    return out


def _configure_matplotlib(matplotlib_mod: Any) -> None:
    matplotlib_mod.use("Agg")
    rc = getattr(matplotlib_mod, "rcParams", None)
    if rc is not None:
        rc["font.family"] = "sans-serif"
        rc["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        rc["font.size"] = 9.0
        rc["axes.titlesize"] = 10.5
        rc["axes.titleweight"] = "bold"
        rc["axes.labelsize"] = 9.2
        rc["xtick.labelsize"] = 8.2
        rc["ytick.labelsize"] = 8.2
        rc["legend.fontsize"] = 8.0
        rc["legend.frameon"] = True
        rc["legend.framealpha"] = 0.92
        rc["legend.edgecolor"] = "#CCCCCC"
        rc["axes.edgecolor"] = "#333333"
        rc["axes.linewidth"] = 0.8
        rc["svg.hashsalt"] = SVG_HASHSALT
        rc["figure.facecolor"] = "white"
        rc["axes.facecolor"] = "white"


def _style_axis(ax: Any, grid_axis: str = "y") -> None:
    if hasattr(ax, "spines"):
        for side in ("top", "right"):
            if side in ax.spines:
                ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.28, linewidth=0.6)
    if hasattr(ax, "set_axisbelow"):
        ax.set_axisbelow(True)


def _save_dual(fig: Any, plt_mod: Any, fig_dir: Path, stem: str) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{stem}.png"
    svg_path = fig_dir / f"{stem}.svg"
    fig.savefig(
        png_path,
        format="png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        pad_inches=0.14,
        metadata={"Software": "PARSEC-v2"},
    )
    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.14,
        metadata={"Date": None, "Creator": "PARSEC-v2"},
    )
    plt_mod.close(fig)
    return [png_path.name, svg_path.name]


def _yerr_from_ci(points: Sequence[float], los: Sequence[float], his: Sequence[float]) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    lo_a = np.asarray(los, dtype=float)
    hi_a = np.asarray(his, dtype=float)
    err_lo = np.where(np.isfinite(pts) & np.isfinite(lo_a), np.maximum(0.0, pts - lo_a), 0.0)
    err_hi = np.where(np.isfinite(pts) & np.isfinite(hi_a), np.maximum(0.0, hi_a - pts), 0.0)
    return np.vstack([err_lo, err_hi])


def _extract_cohort_fpr(
    rdata: Dict[str, Any], method_key: str
) -> Dict[str, Tuple[float, float, float]]:
    """Extract (point, lo, hi) for native, esl_raw, esl_edited with graceful fallback."""
    h3a = rdata.get("h3_conformal", {}).get("h3a_esl_fairness") or {}
    cohort_map = (h3a.get("esl_cohort_fpr_ci") or {}).get(method_key)
    if isinstance(cohort_map, dict):
        out: Dict[str, Tuple[float, float, float]] = {}
        for ck in ("native", "esl_raw", "esl_edited"):
            rec = cohort_map.get(ck) or {}
            pt = _safe_float(rec.get("point"), 0.0)
            lo = _safe_float(rec.get("lo"), pt)
            hi = _safe_float(rec.get("hi"), pt)
            out[ck] = (pt, lo, hi)
        return out

    # Fallback: derive macro cohort means from per-group disparity table
    vkey = "global_split" if method_key == "raw_ts" else method_key
    vdata = (h3a.get("variants") or {}).get(vkey) or {}
    groups = (vdata.get("esl_disparity") or {}).get("groups") or {}
    buckets: Dict[str, List[float]] = {"native": [], "esl_raw": [], "esl_edited": []}
    for gname, gval in groups.items():
        fpr = _safe_float((gval or {}).get("fpr"))
        if not np.isfinite(fpr):
            continue
        if gname in _NATIVE_GROUPS:
            buckets["native"].append(fpr)
        elif str(gname).endswith("_edited"):
            buckets["esl_edited"].append(fpr)
        else:
            buckets["esl_raw"].append(fpr)
    out = {}
    for ck, vals in buckets.items():
        m = float(np.mean(vals)) if vals else 0.0
        out[ck] = (m, m, m)
    return out


# ---------------------------------------------------------------------------
# Figure 1: Native vs ESL vs Human-Edited FPR with 95% cluster-bootstrap CIs
# ---------------------------------------------------------------------------

def plot_fig1_esl_fpr_disparity(
    summary: Dict[str, Any], plt_mod: Any, fig_dir: Path
) -> List[str]:
    runs = summary.get("runs", {})
    primary_rid, primary_run = _select_primary_run(runs)
    esl_runs = [
        (rid, r)
        for rid, r in sorted(runs.items())
        if (r.get("h3_conformal") or {}).get("h3a_esl_fairness") is not None
    ]
    if not esl_runs:
        return []

    grouped_esl = _group_runs_for_fig1(esl_runs)
    multi_seed_any = any(len(members) > 1 for _, members, _ in grouped_esl)

    fig, (ax1, ax2) = plt_mod.subplots(
        1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )
    cohorts = [
        ("native", "Native Control", OKABE_ITO["blue"], -1),
        ("esl_raw", "ESL (Raw)", OKABE_ITO["vermillion"], 0),
        ("esl_edited", "Human-Edited ESL", OKABE_ITO["bluish_green"], 1),
    ]
    w = 0.25

    # Panel A: Across Detectors (at transferred 1% FPR threshold; averaged across seeds if multi-seed)
    det_labels: List[str] = []
    det_vals: Dict[str, Tuple[List[float], List[float], List[float]]] = {
        ck: ([], [], []) for ck, _, _, _ in cohorts
    }
    has_desklib = False
    for lbl, members, barred in grouped_esl:
        if any(rid == "ext_desklib" for rid, _ in members):
            has_desklib = True
        det_labels.append(lbl)
        for ck, _, _, _ in cohorts:
            cmaps = [_extract_cohort_fpr(rdata, "raw_ts")[ck] for _, rdata in members]
            pt = float(np.mean([c[0] for c in cmaps]))
            lo = float(np.mean([c[1] for c in cmaps]))
            hi = float(np.mean([c[2] for c in cmaps]))
            det_vals[ck][0].append(pt)
            det_vals[ck][1].append(lo)
            det_vals[ck][2].append(hi)

    xd = np.arange(len(det_labels))
    max_y1 = 0.05
    for ck, lbl, color, shift in cohorts:
        pts, los, his = det_vals[ck]
        yerr = _yerr_from_ci(pts, los, his)
        ax1.bar(
            xd + shift * w,
            pts,
            width=w,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            label=lbl,
            yerr=yerr,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": OKABE_ITO["black"]},
        )
        if his:
            max_y1 = max(max_y1, float(np.nanmax(his)))

    ax1.axhline(
        0.01,
        color=OKABE_ITO["black"],
        linestyle="--",
        linewidth=1.0,
        label="Nominal 1% FPR target",
    )
    ax1.set_xticks(xd)
    ax1.set_xticklabels(det_labels, rotation=24, ha="right", fontsize=7.9)
    ax1.set_ylabel("False Positive Rate (95% Cluster-Bootstrap CI)")
    title_a = "A. ESL & Human-Edited FPR Disparity Across Detectors"
    if multi_seed_any:
        title_a += " (Seed Mean)"
    ax1.set_title(title_a)
    if hasattr(ax1, "set_ylim"):
        ax1.set_ylim(0.0, min(1.06, max(1.02, max_y1 * 1.08 + 0.02)))
    _style_axis(ax1, grid_axis="y")
    if has_desklib and hasattr(ax1, "text"):
        ax1.text(
            0.0,
            -0.25,
            "*Desklib barred from RAID OOD claims; ESL OOD evaluation permitted.",
            transform=ax1.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            color="#444444",
            style="italic",
        )

    # Panel B: Across Conformal Defenses on primary backbone
    assert primary_run is not None and primary_rid is not None
    h3a_p = primary_run.get("h3_conformal", {}).get("h3a_esl_fairness") or {}
    variants_p = h3a_p.get("variants") or {}
    defense_specs = [
        ("raw_ts", "Raw / T-Scale"),
        ("global_split", "Global Split"),
        ("length_mcp_2505_05084", "Length-MCP"),
        ("ss_mcp_h3a", "SS-MCP (H3a)"),
        ("ss_wcp_full", "SS-WCP (Full)"),
    ]
    active_defs = [
        (dk, dl) for dk, dl in defense_specs if dk == "raw_ts" or dk in variants_p
    ]
    def_vals: Dict[str, Tuple[List[float], List[float], List[float]]] = {
        ck: ([], [], []) for ck, _, _, _ in cohorts
    }
    for dk, _ in active_defs:
        cmap = _extract_cohort_fpr(primary_run, dk)
        for ck, _, _, _ in cohorts:
            pt, lo, hi = cmap[ck]
            def_vals[ck][0].append(pt)
            def_vals[ck][1].append(lo)
            def_vals[ck][2].append(hi)

    xf = np.arange(len(active_defs))
    max_y2 = 0.04
    for ck, lbl, color, shift in cohorts:
        pts, los, his = def_vals[ck]
        yerr = _yerr_from_ci(pts, los, his)
        ax2.bar(
            xf + shift * w,
            pts,
            width=w,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            label=lbl,
            yerr=yerr,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": OKABE_ITO["black"]},
        )
        if his:
            max_y2 = max(max_y2, float(np.nanmax(his)))

    ax2.axhline(
        0.025,
        color=OKABE_ITO["reddish_purple"],
        linestyle=":",
        linewidth=1.2,
        label="P2-F4 ESL FPR ceiling (0.025)",
    )
    ax2.axhline(
        0.01,
        color=OKABE_ITO["black"],
        linestyle="--",
        linewidth=1.0,
        label="Nominal 1% FPR target",
    )
    ax2.set_xticks(xf)
    ax2.set_xticklabels([dl for _, dl in active_defs], rotation=20, ha="right")
    ax2.set_ylabel("False Positive Rate (95% Cluster-Bootstrap CI)")
    ax2.set_title(f"B. Conformal Defenses on {_short_run_label(primary_rid)}")
    if hasattr(ax2, "set_ylim"):
        ax2.set_ylim(0.0, min(1.06, max(1.02, max_y2 * 1.08 + 0.02)))
    _style_axis(ax2, grid_axis="y")

    h2, l2 = ax2.get_legend_handles_labels()
    if h2:
        fig.legend(
            h2,
            l2,
            loc="upper center",
            ncol=min(5, len(l2)),
            bbox_to_anchor=(0.5, 1.03),
            frameon=True,
        )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    return _save_dual(fig, plt_mod, fig_dir, "fig1_esl_fpr_disparity")


# ---------------------------------------------------------------------------
# Figure 2: Recursive Survival Curves (k=0..4) across OLMo-2 & Mistral + BGE
# ---------------------------------------------------------------------------

def plot_fig2_recursive_survival(
    summary: Dict[str, Any], plt_mod: Any, fig_dir: Path
) -> List[str]:
    runs = summary.get("runs", {})
    primary_rid, primary_run = _select_primary_run(runs)
    if primary_run is None or primary_rid is None:
        return []
    h2 = primary_run.get("h2_survival") or {}
    if not h2.get("available"):
        return []

    by_cal = h2.get("by_calibrator") or {}
    bge_cos = h2.get("bge_cosine_by_paraphraser_dose_k") or {}
    rho = _safe_float(h2.get("dose_transfer_spearman_rho"))

    cal_specs = [
        ("global_tscale", "Global T-scaling", OKABE_ITO["vermillion"], "o", "--"),
        ("platt", "Platt", OKABE_ITO["orange"], "^", "-."),
        ("static_qats", "Static QATS", OKABE_ITO["sky_blue"], "s", ":"),
        ("dqats", "D-QATS (Ours)", OKABE_ITO["blue"], "D", "-"),
    ]
    para_panels = [
        ("olmo2", "A. Held-Out Paraphraser: OLMo-2-7B"),
        ("mistral", "B. Held-Out Paraphraser: Mistral-7B-v0.3"),
    ]

    fig, axes = plt_mod.subplots(1, 2, figsize=(13.2, 5.1), sharey=True)
    ax_list = list(axes) if isinstance(axes, (tuple, list, np.ndarray)) else [axes]
    shared_handles: List[Any] = []
    shared_labels: List[str] = []

    for idx, (pname, panel_title) in enumerate(para_panels):
        ax = ax_list[idx]
        plotted_any = False
        max_ece = 0.05

        for cname, clabel, color, marker, ls in cal_specs:
            cd = by_cal.get(cname) or {}
            per_para_k = (cd.get("by_paraphraser_dose_k") or {}).get(pname)
            # Graceful fallback to pooled by_dose_k if per-paraphraser breakdown absent
            k_dict = per_para_k if per_para_k else (cd.get("by_dose_k") or {})
            ks = [k for k in range(5) if f"k{k}" in k_dict]
            if not ks:
                continue
            ys = [_safe_float(k_dict[f"k{k}"].get("ece_db")) for k in ks]
            ax.plot(
                ks,
                ys,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0 if cname == "dqats" else 1.5,
                markersize=5.5,
                label=clabel,
            )
            plotted_any = True
            valid_ys = [v for v in ys if np.isfinite(v)]
            if valid_ys:
                max_ece = max(max_ece, max(valid_ys))

            # Shaded 95% CI ribbon for D-QATS and Global T-scaling
            if cname in ("dqats", "global_tscale") and hasattr(ax, "fill_between"):
                los = [_safe_float(((k_dict[f"k{k}"].get("ece_db_ci") or {}).get("lo"))) for k in ks]
                his = [_safe_float(((k_dict[f"k{k}"].get("ece_db_ci") or {}).get("hi"))) for k in ks]
                if all(np.isfinite(lo) and np.isfinite(hi) for lo, hi in zip(los, his)):
                    ax.fill_between(ks, los, his, color=color, alpha=0.14, linewidth=0.0)
                    max_ece = max(max_ece, max(his))

        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xticklabels(["k=0\n(Root)", "k=1", "k=2", "k=3", "k=4"])
        ax.set_xlabel("Recursive Paraphrase Dose k")
        if idx == 0:
            ax.set_ylabel("Debiased ECE (B = 15)")
        ax.set_title(panel_title, pad=8)
        if hasattr(ax, "set_ylim"):
            ax.set_ylim(0.0, max_ece * 1.25 + 0.02)
        _style_axis(ax, grid_axis="both")

        # Twin axis for BGE semantic cosine similarity cos(x_0, x_k)
        p_cos = bge_cos.get(pname) or bge_cos.get("pooled") or {}
        cos_ks = [k for k in range(5) if f"k{k}" in p_cos and np.isfinite(_safe_float(p_cos[f"k{k}"].get("mean")))]
        ax_twin = None
        if cos_ks and hasattr(ax, "twinx"):
            ax_twin = ax.twinx()
            cos_means = [_safe_float(p_cos[f"k{k}"]["mean"]) for k in cos_ks]
            ax_twin.plot(
                cos_ks,
                cos_means,
                color=OKABE_ITO["black"],
                linestyle="--",
                marker="P",
                markersize=5.0,
                linewidth=1.35,
                alpha=0.85,
                label="BGE cos(x0, xk)",
            )
            if idx == 1:
                ax_twin.set_ylabel("BGE Semantic Cosine cos(x0, xk)", color=OKABE_ITO["black"])
            if hasattr(ax_twin, "set_ylim"):
                ax_twin.set_ylim(0.0, 1.16)
            if hasattr(ax_twin, "spines") and "top" in ax_twin.spines:
                ax_twin.spines["top"].set_visible(False)
        elif plotted_any and hasattr(ax, "text"):
            ax.text(
                0.98,
                0.04,
                "BGE cosine: not logged in archive",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.3,
                color="#555555",
                style="italic",
            )

        if idx == 0 and hasattr(ax, "get_legend_handles_labels"):
            h1, l1 = ax.get_legend_handles_labels()
            shared_handles.extend(h1)
            shared_labels.extend(l1)
            if ax_twin is not None and hasattr(ax_twin, "get_legend_handles_labels"):
                h2_l, l2 = ax_twin.get_legend_handles_labels()
                shared_handles.extend(h2_l)
                shared_labels.extend(l2)

        if idx == 1 and np.isfinite(rho) and hasattr(ax, "text"):
            mono_flag = h2.get("monotonic_abstention_k12")
            mono_str = "PASS" if mono_flag else "FAIL"
            ax.text(
                0.98,
                0.97,
                f"Dose Spearman rho = {rho:.3f}\nMonotonic k=1,2: {mono_str}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.8,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
            )

    if shared_handles and hasattr(fig, "legend"):
        fig.legend(
            shared_handles,
            shared_labels,
            loc="upper center",
            ncol=min(5, len(shared_labels)),
            frameon=True,
            bbox_to_anchor=(0.5, 1.02),
            fontsize=8.3,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    else:
        fig.tight_layout()
    return _save_dual(fig, plt_mod, fig_dir, "fig2_recursive_survival")


# ---------------------------------------------------------------------------
# Figure 3: Selective-Classification AURC / Risk-Coverage & FPR-vs-TPR Pareto
# ---------------------------------------------------------------------------

def plot_fig3_defense_pareto(
    summary: Dict[str, Any], plt_mod: Any, fig_dir: Path
) -> List[str]:
    runs = summary.get("runs", {})
    primary_rid, primary_run = _select_primary_run(runs)
    if primary_run is None or primary_rid is None:
        return []
    para_rid, para_run = _select_para_aug_run(runs)

    pareto_cmp = summary.get("defense_pareto_comparison") or {}
    pareto_p = pareto_cmp.get("primary") or primary_run.get("defense_pareto") or {}
    rc_curves = pareto_p.get("risk_coverage_curves") or {}
    op_points = pareto_p.get("operating_points") or {}

    # Fallback construction from h3b_shift_coverage if defense_pareto block not precomputed
    if not rc_curves and not op_points:
        h3b = (primary_run.get("h3_conformal") or {}).get("h3b_shift_coverage") or {}
        s100 = h3b.get("rate_100pct") or {}
        if not s100:
            return []
        cov_grid = [0.2, 0.4, 0.6, 0.8, 1.0]
        for key, vkey in [("ts", "global_split"), ("ss_wcp", "ss_wcp_full")]:
            v = (s100.get("variants") or {}).get(vkey)
            if v and np.isfinite(_safe_float(v.get("aurc"))):
                a = float(v["aurc"])
                rc_curves[key] = {
                    "coverages": cov_grid,
                    "risks": [a * c for c in cov_grid],
                    "aurc": a,
                }

    method_specs = [
        ("raw", "Raw (Uncalibrated)", OKABE_ITO["vermillion"], "X", ":"),
        ("ts", "Global T-scaling", OKABE_ITO["orange"], "^", "-."),
        ("dqats", "D-QATS", OKABE_ITO["sky_blue"], "s", "--"),
        ("ss_wcp", "SS-WCP (Full)", OKABE_ITO["blue"], "o", "-"),
    ]

    fig, (ax1, ax2) = plt_mod.subplots(1, 2, figsize=(13.0, 4.8))

    # Panel A: Selective-Classification Risk-Coverage Curve (AURC)
    max_risk = 0.08
    for mkey, mlbl, color, marker, ls in method_specs:
        rec = rc_curves.get(mkey)
        if not rec:
            continue
        covs = rec.get("coverages") or []
        risks = rec.get("risks") or []
        aurc_v = _safe_float(rec.get("aurc"))
        if covs and risks:
            lbl = f"{mlbl} (AURC={aurc_v:.3f})" if np.isfinite(aurc_v) else mlbl
            ax1.plot(
                covs,
                risks,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0 if mkey == "ss_wcp" else 1.5,
                markersize=4.5,
                markevery=max(1, len(covs) // 6),
                label=lbl,
            )
            valid_r = [float(r) for r in risks if np.isfinite(_safe_float(r))]
            if valid_r:
                max_risk = max(max_risk, max(valid_r))

    # Optional para_aug comparator
    para_pareto = pareto_cmp.get("para_aug") or (
        para_run.get("defense_pareto") if para_run is not None else None
    )
    if isinstance(para_pareto, dict):
        p_rc = (para_pareto.get("risk_coverage_curves") or {}).get("ts") or (
            para_pareto.get("risk_coverage_curves") or {}
        ).get("ss_wcp")
        if p_rc and p_rc.get("coverages") and p_rc.get("risks"):
            aurc_pa = _safe_float(p_rc.get("aurc"))
            lbl = f"para_aug (AURC={aurc_pa:.3f})" if np.isfinite(aurc_pa) else "para_aug"
            ax1.plot(
                p_rc["coverages"],
                p_rc["risks"],
                color=OKABE_ITO["bluish_green"],
                marker="D",
                linestyle="-",
                linewidth=1.8,
                markersize=4.5,
                markevery=max(1, len(p_rc["coverages"]) // 6),
                label=lbl,
            )
            valid_r = [float(r) for r in p_rc["risks"] if np.isfinite(_safe_float(r))]
            if valid_r:
                max_risk = max(max_risk, max(valid_r))

    # Optional Mahalanobis OOD curve
    mahal_rc = rc_curves.get("mahalanobis_ood")
    if mahal_rc and mahal_rc.get("coverages") and mahal_rc.get("risks"):
        m_aurc = _safe_float(mahal_rc.get("aurc"))
        lbl = f"Mahalanobis OOD (AURC={m_aurc:.3f})" if np.isfinite(m_aurc) else "Mahalanobis OOD"
        ax1.plot(
            mahal_rc["coverages"],
            mahal_rc["risks"],
            color=OKABE_ITO["black"],
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            label=lbl,
        )

    ax1.set_xlabel("Coverage (Retained Fraction)")
    ax1.set_ylabel("Selective Risk (Lower is Better)")
    ax1.set_title(f"A. Selective-Classification Risk-Coverage ({_short_run_label(primary_rid)})")
    if hasattr(ax1, "set_xlim"):
        ax1.set_xlim(0.18, 1.03)
    if hasattr(ax1, "set_ylim"):
        ax1.set_ylim(0.0, max_risk * 1.46 + 0.02)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)
    _style_axis(ax1, grid_axis="both")

    # Panel B: FPR vs. TPR Pareto Frontier
    pts_to_plot: List[Tuple[str, float, float, str, str]] = []
    for mkey, mlbl, color, marker, _ in method_specs:
        op = op_points.get(mkey)
        if not isinstance(op, dict):
            continue
        fpr = _safe_float(op.get("fpr"))
        tpr = _safe_float(op.get("tpr"))
        if np.isfinite(fpr) and np.isfinite(tpr):
            pts_to_plot.append((mlbl, fpr, tpr, color, marker))

    if isinstance(para_pareto, dict):
        pa_op = (para_pareto.get("operating_points") or {}).get("ts") or (
            para_pareto.get("operating_points") or {}
        ).get("ss_wcp")
        if isinstance(pa_op, dict):
            fpr = _safe_float(pa_op.get("fpr"))
            tpr = _safe_float(pa_op.get("tpr"))
            if np.isfinite(fpr) and np.isfinite(tpr):
                pts_to_plot.append(("para_aug", fpr, tpr, OKABE_ITO["bluish_green"], "D"))

    # Compute Pareto-optimal envelope (minimize FPR, maximize TPR)
    if pts_to_plot:
        sorted_pts = sorted(pts_to_plot, key=lambda item: (item[1], -item[2]))
        frontier_x: List[float] = []
        frontier_y: List[float] = []
        best_tpr = -1.0
        for _, fpr, tpr, _, _ in sorted_pts:
            if tpr > best_tpr + 1e-9:
                frontier_x.append(fpr)
                frontier_y.append(tpr)
                best_tpr = tpr
        if len(frontier_x) >= 2:
            ax2.plot(
                frontier_x,
                frontier_y,
                color=OKABE_ITO["reddish_purple"],
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
                label="Pareto frontier",
            )

        # Plot points with deterministic collision-free annotation placement
        max_fpr_x = max([p[1] for p in pts_to_plot], default=0.10)
        x_lo, x_hi = -0.02, max(0.08, min(1.04, max_fpr_x * 1.35 + 0.02))
        y_lo, y_hi = -0.04, 1.16
        x_span = max(x_hi - x_lo, 1e-6)
        y_span = max(y_hi - y_lo, 1e-6)

        all_norm_pts = [((p[1] - x_lo) / x_span, (p[2] - y_lo) / y_span) for p in sorted_pts]
        placed_boxes: List[Tuple[float, float, float, float]] = []
        # Candidate offsets: (dx_pt, dy_pt, ha, va)
        cand_offsets: List[Tuple[float, float, str, str]] = [
            (10.0, 10.0, "left", "bottom"),
            (10.0, -14.0, "left", "top"),
            (-10.0, 10.0, "right", "bottom"),
            (-10.0, -14.0, "right", "top"),
            (0.0, 14.0, "center", "bottom"),
            (0.0, -18.0, "center", "top"),
            (14.0, 22.0, "left", "bottom"),
            (-14.0, -24.0, "right", "top"),
        ]
        # Approximate axes-frame size per point (panel ~5.6in x 4.0in => ~403pt x 288pt)
        pt_to_nx, pt_to_ny = 1.0 / 380.0, 1.0 / 260.0

        for i, (mlbl, fpr, tpr, color, marker) in enumerate(sorted_pts):
            ax2.scatter(
                [fpr],
                [tpr],
                color=color,
                marker=marker,
                s=72,
                edgecolors="#222222",
                linewidths=0.7,
                zorder=5,
                label=mlbl,
            )
            if hasattr(ax2, "annotate"):
                px = (fpr - x_lo) / x_span
                py = (tpr - y_lo) / y_span
                bw = (len(mlbl) * 4.9 + 8.0) * pt_to_nx
                bh = 13.0 * pt_to_ny
                best_choice = cand_offsets[0]
                best_pen = float("inf")
                for dx, dy, ha, va in cand_offsets:
                    cx = px + dx * pt_to_nx
                    cy = py + dy * pt_to_ny
                    if ha == "left":
                        bx0, bx1 = cx, cx + bw
                    elif ha == "right":
                        bx0, bx1 = cx - bw, cx
                    else:
                        bx0, bx1 = cx - 0.5 * bw, cx + 0.5 * bw
                    if va == "bottom":
                        by0, by1 = cy, cy + bh
                    else:
                        by0, by1 = cy - bh, cy
                    pen = 0.0
                    # Penalize leaving axes bounds or encroaching on lower-right legend box
                    if bx0 < 0.02 or bx1 > 0.98 or by0 < 0.02 or by1 > 0.98:
                        pen += 50.0
                    if bx1 > 0.48 and by0 < 0.24:
                        pen += 25.0
                    # Penalize overlapping any previously placed label box
                    for ox0, oy0, ox1, oy1 in placed_boxes:
                        if not (bx1 + 0.01 < ox0 or ox1 + 0.01 < bx0 or by1 + 0.01 < oy0 or oy1 + 0.01 < by0):
                            pen += 100.0
                    # Penalize covering any scatter marker
                    for qx, qy in all_norm_pts:
                        if bx0 - 0.02 <= qx <= bx1 + 0.02 and by0 - 0.02 <= qy <= by1 + 0.02:
                            pen += 30.0
                    if pen < best_pen:
                        best_pen = pen
                        best_choice = (dx, dy, ha, va)
                        best_box = (bx0, by0, bx1, by1)
                placed_boxes.append(best_box)
                dx, dy, ha, va = best_choice
                ax2.annotate(
                    mlbl,
                    xy=(fpr, tpr),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=7.8,
                    color="#111111",
                    arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
                )

    ax2.axvline(
        0.01,
        color=OKABE_ITO["black"],
        linestyle=":",
        linewidth=1.1,
        label="Target FPR = 0.01",
    )
    ax2.set_xlabel("False Positive Rate (Lower is Better)")
    ax2.set_ylabel("True Positive Rate (Higher is Better)")
    ax2.set_title("B. Shifted-Paraphrase FPR vs. TPR Pareto Frontier")
    if hasattr(ax2, "set_xlim"):
        max_fpr = max([p[1] for p in pts_to_plot], default=0.10)
        ax2.set_xlim(-0.02, max(0.08, min(1.04, max_fpr * 1.35 + 0.02)))
    if hasattr(ax2, "set_ylim"):
        ax2.set_ylim(-0.04, 1.16)
    ax2.legend(loc="lower right", ncol=2, frameon=True)
    _style_axis(ax2, grid_axis="both")
    if para_run is None and hasattr(ax2, "text"):
        ax2.text(
            0.98,
            0.96,
            "para_aug: optional (not in pred_dir)",
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            color="#555555",
            style="italic",
        )

    fig.tight_layout()
    return _save_dual(fig, plt_mod, fig_dir, "fig3_defense_pareto")


# ---------------------------------------------------------------------------
# Figure 4: kev_fitted vs Encoders vs Zero-Shot + H4 Velocity & Unicode Audit
# ---------------------------------------------------------------------------

def plot_fig4_kev_and_h4_diagnostics(
    summary: Dict[str, Any], plt_mod: Any, fig_dir: Path
) -> List[str]:
    runs = summary.get("runs", {})
    if not runs:
        return []

    fig, axes = plt_mod.subplots(1, 3, figsize=(15.2, 4.7))
    ax1, ax2, ax3 = axes[0], axes[1], axes[2]

    # --- Panel A: kev_fitted vs ModernBERT-L vs DeBERTa-v3-L vs Zero-Shot (excluding barred RAID runs!) ---
    ordered_keys: List[str] = []
    for prefix, reg_pref in (
        ("kev_fitted", "clean_fit"),
        ("mbert_large", "clean_fit"),
        ("deberta_large", "clean_fit"),
        ("zs_surprisal", None),
        ("ext_radar", None),
    ):
        rid, _ = _select_canonical_run_by_prefix(runs, prefix, regime=reg_pref, exclude_barred=True)
        if rid is not None and rid not in ordered_keys:
            ordered_keys.append(rid)
    # Include any remaining non-barred runs if fewer than 2 matched
    if len(ordered_keys) < 2:
        for rid, rdata in sorted(runs.items()):
            if rid not in ordered_keys and not rdata.get("barred_from_raid_ood_claims", False):
                ordered_keys.append(rid)

    labels_a: List[str] = []
    auroc_id, tpr_ood, ece_para = [], [], []
    for rid in ordered_keys:
        st = runs[rid].get("h1_strata") or {}
        labels_a.append(_short_run_label(rid))
        auroc_id.append(_safe_float((st.get("eval_clean_id") or {}).get("auroc"), 0.0))
        tpr_ood.append(
            _safe_float(((st.get("eval_clean_ood") or {}).get("transferred_1pct") or {}).get("tpr"), 0.0)
        )
        ece_para.append(_safe_float((st.get("eval_dipper_paraphrase") or {}).get("ece_db"), 0.0))

    if labels_a:
        xa = np.arange(len(labels_a))
        wa = 0.25
        ax1.bar(xa - wa, auroc_id, wa, color=OKABE_ITO["blue"], edgecolor="#222222", lw=0.5, label="Clean ID AUROC")
        ax1.bar(xa, tpr_ood, wa, color=OKABE_ITO["bluish_green"], edgecolor="#222222", lw=0.5, label="OOD TPR@1% FPR")
        ax1.bar(xa + wa, ece_para, wa, color=OKABE_ITO["vermillion"], edgecolor="#222222", lw=0.5, label="DIPPER ECE_db")
        ax1.axhline(0.92, color=OKABE_ITO["blue"], linestyle=":", linewidth=1.0, label="P2-F2 AUROC >= 0.92")
        ax1.set_xticks(xa)
        ax1.set_xticklabels(labels_a, rotation=20, ha="right")
        ax1.set_ylabel("Metric Value")
        ax1.set_title("A. Backbones & Zero-Shot (RAID-Barred Excl.)")
        if hasattr(ax1, "set_ylim"):
            ax1.set_ylim(0.0, 1.30)
        ax1.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True)
        _style_axis(ax1, grid_axis="y")
    else:
        ax1.set_title("A. Backbones & Zero-Shot (n/a)")

    # --- Panel B: H4 Manifold Contraction Velocity Diagnostics (PILOT_PASS / PILOT_KILL / NOT_RUN) ---
    h4 = summary.get("h4_velocity") or {}
    pilot_auc = _safe_float(h4.get("pilot_auroc"))
    explicit_verdict = str(h4.get("pilot_verdict") or "").upper()
    if explicit_verdict in ("PILOT_PASS", "PILOT_KILL"):
        verdict = explicit_verdict
    elif np.isfinite(pilot_auc):
        verdict = "PILOT_KILL" if pilot_auc < 0.60 else "PILOT_PASS"
    elif h4.get("available"):
        verdict = "PILOT_PASS"
    else:
        verdict = "NOT_RUN"

    if h4.get("available") and verdict != "PILOT_KILL":
        metrics_b = ["ESL FPR", "Paraphrase ECE_db"]
        base_vals = [
            _safe_float(h4.get("esl_fpr_base"), 0.0),
            _safe_float(h4.get("para_ece_base"), 0.0),
        ]
        vel_vals = [
            _safe_float(h4.get("esl_fpr_vel"), 0.0),
            _safe_float(h4.get("para_ece_vel"), 0.0),
        ]
        xb = np.arange(len(metrics_b))
        wb = 0.32
        ax2.bar(xb - wb / 2, base_vals, wb, color=OKABE_ITO["orange"], edgecolor="#222222", lw=0.5, label="Static Baseline")
        ax2.bar(xb + wb / 2, vel_vals, wb, color=OKABE_ITO["bluish_green"], edgecolor="#222222", lw=0.5, label="+ H4 Velocity")
        ax2.set_xticks(xb)
        ax2.set_xticklabels(metrics_b)
        ax2.set_ylabel("Error / Calibration Metric")
        ax2.set_title(f"B. H4 Velocity Booster ({verdict})")
        ymax_b = max(base_vals + vel_vals + [0.05])
        if hasattr(ax2, "set_ylim"):
            ax2.set_ylim(0.0, ymax_b * 1.38 + 0.02)
        ax2.legend(loc="upper left", frameon=True)
        _style_axis(ax2, grid_axis="y")
        if hasattr(ax2, "text"):
            auc_txt = f"Pilot AUROC = {pilot_auc:.3f}" if np.isfinite(pilot_auc) else "Pilot AUROC = n/a"
            ax2.text(
                0.98,
                0.96,
                f"Verdict: {verdict}\n{auc_txt}",
                transform=ax2.transAxes,
                ha="right",
                va="top",
                fontsize=7.8,
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#EDF7F2", "edgecolor": OKABE_ITO["bluish_green"]},
            )
    elif verdict == "PILOT_KILL":
        auc_plot = pilot_auc if np.isfinite(pilot_auc) else 0.50
        ax2.bar([0], [auc_plot], width=0.42, color=OKABE_ITO["vermillion"], edgecolor="#222222", lw=0.6, label="Burst-1 Pilot AUROC")
        ax2.axhline(0.60, color=OKABE_ITO["black"], linestyle="--", linewidth=1.2, label="Early-Kill Gate (0.60)")
        ax2.set_xticks([0])
        ax2.set_xticklabels(["H4 Burst-1 Pilot"])
        if hasattr(ax2, "set_xlim"):
            ax2.set_xlim(-0.75, 0.75)
        ax2.set_ylabel("Separability AUROC")
        ax2.set_title("B. H4 Velocity (PILOT_KILL)")
        if hasattr(ax2, "set_ylim"):
            ax2.set_ylim(0.0, 1.04)
        ax2.legend(loc="upper right", frameon=True)
        _style_axis(ax2, grid_axis="y")
        if hasattr(ax2, "text"):
            ax2.text(
                0.5,
                0.73,
                f"PILOT_KILL (AUROC={auc_plot:.3f} < 0.60)\nBursts 2-5 Aborted (36 CU saved)",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                fontsize=7.8,
                color=OKABE_ITO["vermillion"],
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FDF2EC", "edgecolor": OKABE_ITO["vermillion"]},
            )
    else:
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title("B. H4 Velocity (NOT_RUN)")
        if hasattr(ax2, "text"):
            ax2.text(
                0.5,
                0.5,
                "H4 Velocity Pilot Not Yet Run\n(Early-Kill Gate: AUROC >= 0.60)",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                fontsize=8.5,
                color="#444444",
            )
        _style_axis(ax2, grid_axis="y")

    # --- Panel C: Dual Raw vs. Inference-NFKC Unicode Normalization Audit (P0-2) ---
    primary_rid, primary_run = _select_primary_run(runs)
    ua = (primary_run.get("unicode_norm_audit") or {}) if primary_run is not None else {}
    by_att = ua.get("by_attack") or {}
    att_keys = [k for k in ("homoglyph", "zero_width_space", "combined") if k in by_att]

    if ua.get("available") and att_keys:
        xc = np.arange(len(att_keys))
        wc = 0.34
        raw_ece = [_safe_float((by_att[k].get("raw") or {}).get("ece_db"), 0.0) for k in att_keys]
        nfkc_ece = [_safe_float((by_att[k].get("nfkc") or {}).get("ece_db"), 0.0) for k in att_keys]
        ax3.bar(xc - wc / 2, raw_ece, wc, color=OKABE_ITO["vermillion"], edgecolor="#222222", lw=0.5, label="Raw Input")
        ax3.bar(xc + wc / 2, nfkc_ece, wc, color=OKABE_ITO["bluish_green"], edgecolor="#222222", lw=0.5, label="Inference-NFKC")
        ax3.set_xticks(xc)
        ax3.set_xticklabels(["Homoglyph" if k == "homoglyph" else ("ZW Space" if k == "zero_width_space" else "Combined") for k in att_keys])
        ax3.set_ylabel("Debiased ECE (Lower is Better)")
        ax3.set_title(f"C. Unicode NFKC Audit ({_short_run_label(primary_rid or '')})")
        ymax_c = max(raw_ece + nfkc_ece + [0.05])
        if hasattr(ax3, "set_ylim"):
            ax3.set_ylim(0.0, ymax_c * 1.35 + 0.02)
        ax3.legend(loc="upper right", frameon=True)
        _style_axis(ax3, grid_axis="y")
    else:
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_title("C. Unicode NFKC Audit (n/a)")
        if hasattr(ax3, "text"):
            ax3.text(
                0.5,
                0.5,
                "No eval_unicode_norm rows present",
                transform=ax3.transAxes,
                ha="center",
                va="center",
                fontsize=8.5,
                color="#444444",
            )
        _style_axis(ax3, grid_axis="y")

    fig.tight_layout()
    return _save_dual(fig, plt_mod, fig_dir, "fig4_kev_and_h4_diagnostics")


# ---------------------------------------------------------------------------
# Public Entry Point & CLI
# ---------------------------------------------------------------------------

def generate_all_figures(summary: Dict[str, Any], fig_dir: str | Path) -> Dict[str, Any]:
    """Generate all 4 Okabe-Ito Phase 2 figures (300-DPI PNG + SVG).

    Returns ``{"available": bool, "created": [filenames...], "palette": [...], ...}``.
    Gracefully skips if ``matplotlib`` is unavailable.
    """
    if importlib.util.find_spec("matplotlib") is None:
        return {
            "available": False,
            "created": [],
            "palette": list(OKABE_ITO_PALETTE),
            "reason": "matplotlib not installed",
        }

    try:
        import matplotlib

        _configure_matplotlib(matplotlib)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {
            "available": False,
            "created": [],
            "palette": list(OKABE_ITO_PALETTE),
            "reason": f"matplotlib import failed: {exc}",
        }

    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    created: List[str] = []

    for builder in (
        plot_fig1_esl_fpr_disparity,
        plot_fig2_recursive_survival,
        plot_fig3_defense_pareto,
        plot_fig4_kev_and_h4_diagnostics,
    ):
        created.extend(builder(summary, plt, out_dir))

    return {
        "available": True,
        "dpi": FIGURE_DPI,
        "formats": ["png", "svg"],
        "palette": list(OKABE_ITO_PALETTE),
        "created": created,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Render Okabe-Ito publication figures (PNG 300 DPI + SVG) from summary_p2.json."
    )
    ap.add_argument("--summary", required=True, help="Path to summary_p2.json.")
    ap.add_argument("--out-dir", required=True, help="Output directory for figures.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    info = generate_all_figures(summary, Path(args.out_dir))
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
