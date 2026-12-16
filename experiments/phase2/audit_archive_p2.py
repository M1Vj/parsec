#!/usr/bin/env python3
"""Read-only lightweight reproducible audit of the PARSEC Phase 2 archive.

Inspects ``results/phase2/summary_p2.json``, ``results/phase2/manifest_p2.json``,
and the ``metadata_json`` header ONLY from each ``*.npz`` under
``results/phase2/predictions/`` via ``np.load(..., allow_pickle=False)`` without
loading any large array payloads.

This script performs zero disk writes, zero network calls, zero training, and
zero reanalysis of full prediction arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[2]
PRIMARY_RUN_DEFAULT = "mbert_large_clean_fit_s42"
H3B_STREAMS: tuple[str, ...] = ("rate_10pct", "rate_30pct", "rate_100pct")
FOUR_TIED_VARIANTS: tuple[str, ...] = (
    "global_split",
    "ss_mcp_h3a",
    "ps_wcp_h3b",
    "ss_wcp_full",
)
ALL_H3B_VARIANTS: tuple[str, ...] = (
    "global_split",
    "length_mcp_2505_05084",
    "ss_mcp_h3a",
    "ps_wcp_h3b",
    "ss_wcp_full",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _extract_finite_float(
    mapping: Any,
    key: str,
    *,
    path: str,
    violations: List[str],
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    tol: float = 1e-12,
) -> Optional[float]:
    """Extract a required finite float from a dict, recording violations instead of failing silently."""
    if not isinstance(mapping, dict) or key not in mapping:
        violations.append(f"{path}:missing")
        return None
    raw = mapping[key]
    if not _is_finite_number(raw):
        violations.append(f"{path}:non_finite:{raw!r}")
        return None
    val = float(raw)
    if lo is not None and val < lo - tol:
        violations.append(f"{path}:below_bound:{val}<{lo}")
        return None
    if hi is not None and val > hi + tol:
        violations.append(f"{path}:above_bound:{val}>{hi}")
        return None
    return val


def _extract_tau_field(
    tau_obj: Any,
    *,
    path: str,
    violations: List[str],
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    tol: float = 1e-12,
) -> tuple[Optional[float], bool]:
    """Parse ``encode_tau_json`` dict into ``(finite_tau_or_none, is_unbounded)``."""
    if not isinstance(tau_obj, dict) or "tau" not in tau_obj:
        violations.append(f"{path}:missing_or_malformed")
        return None, False
    raw_tau = tau_obj["tau"]
    is_unb = bool(tau_obj.get("tau_unbounded", False))
    if raw_tau is None:
        if not is_unb:
            violations.append(f"{path}:null_tau_without_unbounded_flag")
            return None, False
        return None, True
    if is_unb:
        violations.append(f"{path}:finite_tau_with_unbounded_flag")
        return None, True
    if not _is_finite_number(raw_tau):
        violations.append(f"{path}:non_finite:{raw_tau!r}")
        return None, False
    val = float(raw_tau)
    if lo is not None and val < lo - tol:
        violations.append(f"{path}:below_bound:{val}<{lo}")
        return None, False
    if hi is not None and val > hi + tol:
        violations.append(f"{path}:above_bound:{val}>{hi}")
        return None, False
    return val, False


def compute_empirical_weight_tv(weights: Sequence[float]) -> float:
    """Reproduce ``parsec.shift_conformal.barber_tv_bound`` directly from weights.

    Computes ``0.5 * mean(|(w / sum(w)) * n - 1|) = 0.5 * sum(|w_i / sum(w) - 1 / n|)``,
    the total-variation distance between the self-normalized empirical weight distribution
    and the uniform empirical distribution on ``{1, ..., n}``.
    """
    arr = np.asarray(weights, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("weights must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("weights must be finite and non-negative")
    s1 = float(np.sum(arr))
    if not math.isfinite(s1) or s1 <= 0.0:
        raise ValueError("weights must have strictly positive finite sum")
    w_norm = arr / s1
    return float(0.5 * np.mean(np.abs(w_norm * float(arr.size) - 1.0)))


def decompose_binary_set_rates(
    abstain_rate: float,
    mean_set_size: float,
    *,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """Derive exact empty (|C|=0), singleton (|C|=1), and ambiguous (|C|=2) rates.

    For binary prediction sets ``C(x) subseteq {0, 1}`` with ``abstain := (|C| != 1)``:
        a  = p_0 + p_2
        mu = p_1 + 2 * p_2 = 1 + p_2 - p_0
    Solving yields:
        p_0 = (a + 1 - mu) / 2
        p_1 = 1 - a
        p_2 = (a + mu - 1) / 2
    """
    violations: List[str] = []
    if not (_is_finite_number(abstain_rate) and _is_finite_number(mean_set_size)):
        return {
            "abstain_rate": None,
            "mean_set_size": None,
            "empty_rate": None,
            "singleton_rate": None,
            "ambiguous_rate": None,
            "simplex_sum": None,
            "valid": False,
            "violations": ["non_finite_input"],
        }

    a = float(abstain_rate)
    mu = float(mean_set_size)
    if a < -tol or a > 1.0 + tol:
        violations.append(f"abstain_rate_out_of_bounds:{a}")
    if mu < -tol or mu > 2.0 + tol:
        violations.append(f"mean_set_size_out_of_bounds:{mu}")
    if abs(mu - 1.0) > a + tol:
        violations.append(f"abs_mean_minus_1_exceeds_abstain:|{mu - 1.0}|>{a}")

    p0 = 0.5 * (a + 1.0 - mu)
    p1 = 1.0 - a
    p2 = 0.5 * (a + mu - 1.0)
    simplex_sum = p0 + p1 + p2

    for name, val in (("empty_rate", p0), ("singleton_rate", p1), ("ambiguous_rate", p2)):
        if val < -tol or val > 1.0 + tol:
            violations.append(f"{name}_out_of_bounds:{val}")
    if abs(simplex_sum - 1.0) > tol:
        violations.append(f"simplex_sum_mismatch:{simplex_sum}")

    reconstructed_mu = p1 + 2.0 * p2
    reconstructed_a = p0 + p2
    if abs(reconstructed_mu - mu) > tol:
        violations.append(f"mean_set_size_reconstruction_mismatch:{reconstructed_mu}!={mu}")
    if abs(reconstructed_a - a) > tol:
        violations.append(f"abstain_reconstruction_mismatch:{reconstructed_a}!={a}")

    return {
        "abstain_rate": a,
        "mean_set_size": mu,
        "empty_rate": p0,
        "singleton_rate": p1,
        "ambiguous_rate": p2,
        "simplex_sum": simplex_sum,
        "valid": len(violations) == 0,
        "violations": violations,
    }


def audit_aurc_attribution(
    summary: Dict[str, Any],
    *,
    primary_run_id: str = PRIMARY_RUN_DEFAULT,
    tie_tol: float = 1e-12,
    rel_tol: float = 1e-9,
) -> Dict[str, Any]:
    """Independently verify H3b AURC attribution vs Mahalanobis and vs global_split."""
    runs = summary.get("runs") or {}
    if primary_run_id not in runs:
        raise KeyError(f"Primary run {primary_run_id!r} not found in summary['runs']")

    primary_h3b = runs[primary_run_id]["h3_conformal"]["h3b_shift_coverage"]
    primary_streams: Dict[str, Any] = {}
    stored_rel_mismatches: List[str] = []
    violations: List[str] = []

    for stream_key in H3B_STREAMS:
        sc = primary_h3b[stream_key]
        mahal_val = _extract_finite_float(
            sc,
            "mahalanobis_ood_aurc",
            path=f"{primary_run_id}.{stream_key}.mahalanobis_ood_aurc",
            violations=violations,
            lo=0.0,
            hi=1.0,
        )
        mahal_aurc = mahal_val if mahal_val is not None else float("nan")
        if mahal_val is not None and mahal_val <= 0.0:
            violations.append(f"{primary_run_id}.{stream_key}.mahalanobis_ood_aurc:non_positive")
        variants = sc["variants"]
        global_val = _extract_finite_float(
            variants.get("global_split"),
            "aurc",
            path=f"{primary_run_id}.{stream_key}.global_split.aurc",
            violations=violations,
            lo=0.0,
            hi=1.0,
        )
        global_aurc = global_val if global_val is not None else float("nan")

        per_variant: Dict[str, Any] = {}
        for vname in ALL_H3B_VARIANTS:
            vd = variants[vname]
            aurc_val = _extract_finite_float(
                vd,
                "aurc",
                path=f"{primary_run_id}.{stream_key}.{vname}.aurc",
                violations=violations,
                lo=0.0,
                hi=1.0,
            )
            stored_val = _extract_finite_float(
                vd,
                "rel_aurc_vs_mahalanobis",
                path=f"{primary_run_id}.{stream_key}.{vname}.rel_aurc_vs_mahalanobis",
                violations=violations,
            )
            aurc_v = aurc_val if aurc_val is not None else float("nan")
            stored_rel = stored_val if stored_val is not None else float("nan")
            if mahal_val is not None and mahal_val > 0.0 and aurc_val is not None:
                rel_mahal = (mahal_val - aurc_val) / mahal_val
                if stored_val is not None and abs(rel_mahal - stored_val) > rel_tol:
                    stored_rel_mismatches.append(f"{primary_run_id}:{stream_key}:{vname}")
            else:
                rel_mahal = float("nan")
            diff_vs_global = (
                aurc_val - global_val
                if (aurc_val is not None and global_val is not None)
                else float("nan")
            )
            rel_gain_vs_global = (
                ((global_val - aurc_val) / global_val if global_val > 0.0 else 0.0)
                if (aurc_val is not None and global_val is not None)
                else float("nan")
            )
            per_variant[vname] = {
                "aurc": aurc_v,
                "rel_gain_vs_mahalanobis": rel_mahal,
                "stored_rel_aurc_vs_mahalanobis": stored_rel,
                "abs_diff_vs_global": diff_vs_global,
                "rel_gain_vs_global": rel_gain_vs_global,
            }

        four_vals = [per_variant[v]["aurc"] for v in FOUR_TIED_VARIANTS]
        four_finite = all(_is_finite_number(x) for x in four_vals)
        max_four_spread = (max(four_vals) - min(four_vals)) if four_finite else float("nan")
        primary_streams[stream_key] = {
            "n_stream": int(sc["n_stream"]),
            "mahalanobis_ood_aurc": mahal_aurc,
            "four_variant_tie": bool(four_finite and max_four_spread <= tie_tol),
            "four_variant_max_spread": float(max_four_spread),
            "ss_wcp_incremental_gain_vs_global_abs": (
                float(global_aurc - per_variant["ss_wcp_full"]["aurc"])
                if (_is_finite_number(global_aurc) and _is_finite_number(per_variant["ss_wcp_full"]["aurc"]))
                else float("nan")
            ),
            "ss_wcp_incremental_gain_vs_global_rel": float(
                per_variant["ss_wcp_full"]["rel_gain_vs_global"]
            ),
            "variants": per_variant,
        }

    # Verify across all runs on rate_100pct (and summary stats on 30pct/10pct)
    cross_run_by_stream: Dict[str, Any] = {}
    for stream_key in H3B_STREAMS:
        n_runs = 0
        n_global_eq_ss_mcp = 0
        n_ps_wcp_eq_ss_wcp = 0
        n_four_way_exact_tie = 0
        max_abs_diff_sw_vs_global = 0.0
        max_rel_diff_sw_vs_global = 0.0
        per_run_100: Dict[str, Any] = {}

        for rid, rdata in sorted(runs.items()):
            sc = rdata["h3_conformal"]["h3b_shift_coverage"][stream_key]
            v = sc["variants"]
            mahal = _extract_finite_float(
                sc, "mahalanobis_ood_aurc", path=f"{rid}.{stream_key}.mahalanobis_ood_aurc", violations=violations, lo=0.0, hi=1.0
            )
            g = _extract_finite_float(
                v.get("global_split"), "aurc", path=f"{rid}.{stream_key}.global_split.aurc", violations=violations, lo=0.0, hi=1.0
            )
            ss = _extract_finite_float(
                v.get("ss_mcp_h3a"), "aurc", path=f"{rid}.{stream_key}.ss_mcp_h3a.aurc", violations=violations, lo=0.0, hi=1.0
            )
            ps = _extract_finite_float(
                v.get("ps_wcp_h3b"), "aurc", path=f"{rid}.{stream_key}.ps_wcp_h3b.aurc", violations=violations, lo=0.0, hi=1.0
            )
            sw = _extract_finite_float(
                v.get("ss_wcp_full"), "aurc", path=f"{rid}.{stream_key}.ss_wcp_full.aurc", violations=violations, lo=0.0, hi=1.0
            )
            n_runs += 1
            if any(x is None for x in (mahal, g, ss, ps, sw)) or (mahal is not None and mahal <= 0.0):
                if mahal is not None and mahal <= 0.0:
                    violations.append(f"{rid}.{stream_key}.mahalanobis_ood_aurc:non_positive")
                continue

            if abs(g - ss) <= tie_tol:
                n_global_eq_ss_mcp += 1
            if abs(ps - sw) <= tie_tol:
                n_ps_wcp_eq_ss_wcp += 1
            if max(abs(x - g) for x in (ss, ps, sw)) <= tie_tol:
                n_four_way_exact_tie += 1
            abs_d = abs(sw - g)
            rel_d = abs_d / max(g, 1e-12)
            max_abs_diff_sw_vs_global = max(max_abs_diff_sw_vs_global, abs_d)
            max_rel_diff_sw_vs_global = max(max_rel_diff_sw_vs_global, rel_d)

            if stream_key == "rate_100pct":
                per_run_100[rid] = {
                    "mahalanobis_ood_aurc": mahal,
                    "global_split_aurc": g,
                    "ss_wcp_full_aurc": sw,
                    "rel_gain_ss_wcp_vs_mahalanobis": (mahal - sw) / mahal,
                    "rel_gain_global_vs_mahalanobis": (mahal - g) / mahal,
                    "incremental_gain_ss_wcp_vs_global_abs": g - sw,
                    "incremental_gain_ss_wcp_vs_global_rel": (g - sw) / max(g, 1e-12),
                    "four_variant_tie": bool(max(abs(x - g) for x in (ss, ps, sw)) <= tie_tol),
                }

        entry: Dict[str, Any] = {
            "n_runs": n_runs,
            "n_global_eq_ss_mcp": n_global_eq_ss_mcp,
            "n_ps_wcp_eq_ss_wcp": n_ps_wcp_eq_ss_wcp,
            "n_four_way_tie": n_four_way_exact_tie,
            "max_abs_diff_ss_wcp_vs_global": max_abs_diff_sw_vs_global,
            "max_rel_diff_ss_wcp_vs_global": max_rel_diff_sw_vs_global,
        }
        if stream_key == "rate_100pct":
            entry["per_run"] = per_run_100
        cross_run_by_stream[stream_key] = entry

    gate_f5_rel = _extract_finite_float(
        summary.get("gates", {}).get("P2-F5", {}).get("evidence"),
        "rel_aurc_vs_mahalanobis",
        path="gates.P2-F5.evidence.rel_aurc_vs_mahalanobis",
        violations=violations,
    )
    primary_100_rel = primary_streams["rate_100pct"]["variants"]["ss_wcp_full"][
        "rel_gain_vs_mahalanobis"
    ]
    gate_f5_match = bool(
        gate_f5_rel is not None
        and _is_finite_number(primary_100_rel)
        and abs(gate_f5_rel - primary_100_rel) <= rel_tol
    )

    return {
        "primary_run_id": primary_run_id,
        "primary_streams": primary_streams,
        "cross_run_summary": cross_run_by_stream,
        "p2_f5_rel_aurc_matches_recomputed": bool(gate_f5_match),
        "stored_rel_mismatches": stored_rel_mismatches,
        "violations": violations,
        "checks_ok": bool(
            primary_streams["rate_100pct"]["four_variant_tie"]
            and gate_f5_match
            and not stored_rel_mismatches
            and not violations
        ),
    }


def audit_binary_set_decomposition(
    summary: Dict[str, Any],
    *,
    primary_run_id: str = PRIMARY_RUN_DEFAULT,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """Derive empty vs ambiguous set rates across all runs, streams, and H3b variants."""
    runs = summary.get("runs") or {}
    total_cells = 0
    valid_cells = 0
    invalid_cells: List[Dict[str, Any]] = []
    empty_nonzero_cells = 0
    ambiguous_nonzero_cells = 0
    primary_detail: Dict[str, Dict[str, Any]] = {}

    for rid, rdata in sorted(runs.items()):
        h3b = rdata["h3_conformal"]["h3b_shift_coverage"]
        for stream_key in H3B_STREAMS:
            variants = h3b[stream_key]["variants"]
            for vname in ALL_H3B_VARIANTS:
                vd = variants[vname]
                dec = decompose_binary_set_rates(
                    vd.get("abstain_rate"),
                    vd.get("mean_set_size"),
                    tol=tol,
                )
                total_cells += 1
                if dec["valid"]:
                    valid_cells += 1
                else:
                    invalid_cells.append(
                        {"run_id": rid, "stream": stream_key, "variant": vname, **dec}
                    )
                if dec["empty_rate"] is not None and dec["empty_rate"] > tol:
                    empty_nonzero_cells += 1
                if dec["ambiguous_rate"] is not None and dec["ambiguous_rate"] > tol:
                    ambiguous_nonzero_cells += 1

                if rid == primary_run_id:
                    gtau = (vd.get("structure") or {}).get("global_threshold", {}).get("tau")
                    primary_detail.setdefault(stream_key, {})[vname] = {
                        **dec,
                        "global_tau": gtau,
                        "all_abstentions_empty": bool(
                            dec["valid"]
                            and dec["ambiguous_rate"] is not None
                            and abs(dec["ambiguous_rate"]) <= tol
                            and dec["empty_rate"] is not None
                            and abs(dec["empty_rate"] - dec["abstain_rate"]) <= tol
                        ),
                    }

    primary_four_zero_ambiguous = all(
        primary_detail[sk][vn]["all_abstentions_empty"]
        for sk in H3B_STREAMS
        for vn in FOUR_TIED_VARIANTS
    )

    return {
        "primary_run_id": primary_run_id,
        "total_cells": total_cells,
        "valid_cells": valid_cells,
        "invalid_cells": invalid_cells,
        "empty_nonzero_cells": empty_nonzero_cells,
        "ambiguous_nonzero_cells": ambiguous_nonzero_cells,
        "primary_four_variants_all_empty_abstention": bool(primary_four_zero_ambiguous),
        "primary_detail": primary_detail,
        "checks_ok": bool(len(invalid_cells) == 0 and total_cells > 0),
    }


def audit_h4_direction(summary: Dict[str, Any], *, tol: float = 1e-12) -> Dict[str, Any]:
    """Verify H4 velocity test direction, CI sign, Holm rejection, and preserved kill status."""
    violations: List[str] = []
    h4 = summary.get("h4_velocity") or {}
    gate = (summary.get("gates") or {}).get("P2-F6") or {}
    holm_gf = (summary.get("holm_bonferroni") or {}).get("gate_family") or {}
    pd = h4.get("paired_diff_vel_minus_base_para_ece") or {}

    para_base = _extract_finite_float(h4, "para_ece_base", path="h4_velocity.para_ece_base", violations=violations)
    para_vel = _extract_finite_float(h4, "para_ece_vel", path="h4_velocity.para_ece_vel", violations=violations)
    abs_gain = _extract_finite_float(h4, "abs_k2_ece_gain", path="h4_velocity.abs_k2_ece_gain", violations=violations)
    rel_red = _extract_finite_float(h4, "rel_k2_ece_reduction", path="h4_velocity.rel_k2_ece_reduction", violations=violations)
    pilot_auroc = _extract_finite_float(h4, "pilot_auroc", path="h4_velocity.pilot_auroc", violations=violations)
    esl_fpr_base = _extract_finite_float(h4, "esl_fpr_base", path="h4_velocity.esl_fpr_base", violations=violations)
    esl_fpr_vel = _extract_finite_float(h4, "esl_fpr_vel", path="h4_velocity.esl_fpr_vel", violations=violations)
    rel_esl_red = _extract_finite_float(h4, "rel_esl_fpr_reduction", path="h4_velocity.rel_esl_fpr_reduction", violations=violations)

    diff_point = _extract_finite_float(pd, "diff_point", path="h4_velocity.paired_diff.diff_point", violations=violations)
    ci_lo = _extract_finite_float(pd, "lo", path="h4_velocity.paired_diff.lo", violations=violations)
    ci_hi = _extract_finite_float(pd, "hi", path="h4_velocity.paired_diff.hi", violations=violations)
    p_greater = _extract_finite_float(pd, "p_greater", path="h4_velocity.paired_diff.p_greater", violations=violations)
    p_less = _extract_finite_float(pd, "p_less", path="h4_velocity.paired_diff.p_less", violations=violations)
    p_two_sided = _extract_finite_float(pd, "p_two_sided", path="h4_velocity.paired_diff.p_two_sided", violations=violations)

    gate_p_raw = _extract_finite_float(gate, "p_raw", path="gates.P2-F6.p_raw", violations=violations)
    gate_p_holm = _extract_finite_float(gate, "p_holm", path="gates.P2-F6.p_holm", violations=violations)
    holm_reject = bool((holm_gf.get("reject") or {}).get("P2-F6", False))

    diff_consistent = bool(
        para_base is not None
        and para_vel is not None
        and diff_point is not None
        and abs_gain is not None
        and abs((para_vel - para_base) - diff_point) <= tol
        and abs((para_base - para_vel) - abs_gain) <= tol
    )
    uses_two_sided_p = bool(
        gate_p_raw is not None
        and p_two_sided is not None
        and abs(gate_p_raw - p_two_sided) <= tol
    )
    direction_is_degradation = bool(
        diff_point is not None
        and ci_lo is not None
        and p_less is not None
        and diff_point > 0.0
        and ci_lo > 0.0
        and p_less >= 0.999
    )
    holm_rejects_in_degradation_direction = bool(holm_reject and direction_is_degradation)
    formal_kill_preserved = bool(
        gate.get("status") == "kill" and gate.get("reason") == "latency_unjustified_kill"
    )

    return {
        "n_calib_vel": int(h4["n_calib_vel"]) if isinstance(h4.get("n_calib_vel"), int) else None,
        "n_eval_vel": int(h4["n_eval_vel"]) if isinstance(h4.get("n_eval_vel"), int) else None,
        "pilot_auroc": pilot_auroc,
        "pilot_verdict": h4.get("pilot_verdict"),
        "esl_fpr_base": esl_fpr_base,
        "esl_fpr_vel": esl_fpr_vel,
        "rel_esl_fpr_reduction": rel_esl_red,
        "para_ece_base": para_base,
        "para_ece_vel": para_vel,
        "diff_vel_minus_base": diff_point,
        "abs_k2_ece_gain": abs_gain,
        "rel_k2_ece_reduction": rel_red,
        "ci_95_vel_minus_base": [ci_lo, ci_hi],
        "p_greater_vel_worse": p_greater,
        "p_less_vel_better": p_less,
        "p_two_sided": p_two_sided,
        "gate_status": gate.get("status"),
        "gate_reason": gate.get("reason"),
        "gate_p_raw": gate_p_raw,
        "gate_p_holm": gate_p_holm,
        "holm_gate_family_reject": holm_reject,
        "diff_consistent": bool(diff_consistent),
        "gate_uses_two_sided_p": bool(uses_two_sided_p),
        "direction_is_degradation": direction_is_degradation,
        "holm_rejects_in_degradation_direction": holm_rejects_in_degradation_direction,
        "formal_kill_preserved": formal_kill_preserved,
        "violations": violations,
        "checks_ok": bool(
            not violations and diff_consistent and uses_two_sided_p and formal_kill_preserved
        ),
    }


def audit_k1_fallback(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Verify universal K=1 style-Mondrian fallback across all runs and guarded fits."""
    runs = summary.get("runs") or {}
    total_guards = 0
    fallback_count = 0
    non_k1_instances: List[Dict[str, Any]] = []
    candidate_effective_ks: Dict[str, List[int]] = {"4": [], "6": []}
    h3b_ss_mcp_matches_global = 0
    h3b_ss_wcp_matches_ps_wcp = 0
    h3b_stream_run_pairs = 0

    for rid, rdata in sorted(runs.items()):
        h3a_vars = rdata["h3_conformal"]["h3a_esl_fairness"]["variants"]
        for vn in ("ss_mcp_h3a", "ss_wcp_full"):
            g = h3a_vars[vn]["p0_1_guard"]
            total_guards += 1
            if g.get("selected_k") == 1 and g.get("fallback_to_k1") is True:
                fallback_count += 1
            else:
                non_k1_instances.append({"run_id": rid, "scope": f"h3a.{vn}", "guard": g})
            for ck in ("4", "6"):
                if ck in (g.get("candidates") or {}):
                    candidate_effective_ks[ck].append(int(g["candidates"][ck]["effective_k"]))

        h3b = rdata["h3_conformal"]["h3b_shift_coverage"]
        for sk in H3B_STREAMS:
            v = h3b[sk]["variants"]
            h3b_stream_run_pairs += 1
            if (
                v["ss_mcp_h3a"]["coverage"] == v["global_split"]["coverage"]
                and v["ss_mcp_h3a"]["abstain_rate"] == v["global_split"]["abstain_rate"]
                and v["ss_mcp_h3a"]["mean_set_size"] == v["global_split"]["mean_set_size"]
            ):
                h3b_ss_mcp_matches_global += 1
            if (
                v["ss_wcp_full"]["coverage"] == v["ps_wcp_h3b"]["coverage"]
                and v["ss_wcp_full"]["abstain_rate"] == v["ps_wcp_h3b"]["abstain_rate"]
                and v["ss_wcp_full"]["mean_set_size"] == v["ps_wcp_h3b"]["mean_set_size"]
            ):
                h3b_ss_wcp_matches_ps_wcp += 1

            for vn in ("ss_mcp_h3a", "ss_wcp_full"):
                g = v[vn]["p0_1_guard"]
                total_guards += 1
                if g.get("selected_k") == 1 and g.get("fallback_to_k1") is True:
                    fallback_count += 1
                else:
                    non_k1_instances.append({"run_id": rid, "scope": f"h3b.{sk}.{vn}", "guard": g})
                for ck in ("4", "6"):
                    if ck in (g.get("candidates") or {}):
                        candidate_effective_ks[ck].append(int(g["candidates"][ck]["effective_k"]))

    return {
        "n_runs": len(runs),
        "total_guard_instances": total_guards,
        "fallback_to_k1_instances": fallback_count,
        "universal_k1_fallback": bool(total_guards > 0 and fallback_count == total_guards),
        "non_k1_instances": non_k1_instances,
        "candidate_effective_k_unique": {
            ck: sorted(set(vals)) for ck, vals in candidate_effective_ks.items()
        },
        "h3b_stream_run_pairs": h3b_stream_run_pairs,
        "h3b_ss_mcp_identical_to_global": h3b_ss_mcp_matches_global,
        "h3b_ss_wcp_identical_to_ps_wcp": h3b_ss_wcp_matches_ps_wcp,
        "checks_ok": bool(
            total_guards > 0
            and fallback_count == total_guards
            and h3b_ss_mcp_matches_global == h3b_stream_run_pairs
            and h3b_ss_wcp_matches_ps_wcp == h3b_stream_run_pairs
        ),
    }


def _decode_metadata_json_scalar(raw: Any) -> Dict[str, Any]:
    val = raw.item() if hasattr(raw, "item") else raw
    if isinstance(val, bytes):
        val = val.decode("utf-8")
    parsed = json.loads(str(val))
    if not isinstance(parsed, dict):
        raise ValueError(f"metadata_json decoded to {type(parsed).__name__}, expected dict")
    return parsed


def audit_npz_metadata_only(
    pred_dir: Path,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Read ONLY ``metadata_json`` from each NPZ using ``np.load(..., allow_pickle=False)``.

    Never accesses or materializes any large array key.
    """
    npz_paths = sorted(Path(pred_dir).glob("*.npz"))
    files_report: Dict[str, Any] = {}
    errors: List[str] = []

    backbone_files: List[str] = []
    h4_shard_files: List[str] = []
    max_length_by_run: Dict[str, Optional[int]] = {}
    seeds_by_group: Dict[str, List[int]] = {}
    barred_runs: List[str] = []
    radar_inverted_fix_runs: List[str] = []
    summary_meta_mismatches: List[str] = []
    h4_total_docs = 0

    runs_summary = (summary or {}).get("runs") or {}

    for path in npz_paths:
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.files)
            if "metadata_json" not in keys:
                errors.append(f"{path.name}:missing_metadata_json")
                files_report[path.name] = {
                    "keys": keys,
                    "has_metadata_json": False,
                    "metadata": None,
                }
                continue
            try:
                meta = _decode_metadata_json_scalar(z["metadata_json"])
            except Exception as exc:
                errors.append(f"{path.name}:invalid_metadata_json:{exc}")
                files_report[path.name] = {
                    "keys": keys,
                    "has_metadata_json": True,
                    "metadata": None,
                }
                continue

        files_report[path.name] = {
            "keys": keys,
            "has_metadata_json": True,
            "metadata": meta,
        }

        if path.name.startswith("h4_velocity"):
            h4_shard_files.append(path.name)
            if isinstance(meta.get("n_docs"), int):
                h4_total_docs += int(meta["n_docs"])
            continue

        backbone_files.append(path.name)
        run_id = str(meta.get("run_id") or path.stem)
        ml = meta.get("max_length")
        max_length_by_run[run_id] = int(ml) if isinstance(ml, int) else None

        mkey = meta.get("model_key")
        regime = meta.get("regime")
        seed = meta.get("seed")
        if mkey and regime and isinstance(seed, int):
            seeds_by_group.setdefault(f"{mkey}_{regime}", []).append(int(seed))

        if meta.get("barred_from_raid_ood_claims") is True:
            barred_runs.append(run_id)
        if meta.get("inverted_label_fix_applied") is True:
            radar_inverted_fix_runs.append(run_id)

        if run_id in runs_summary:
            if runs_summary[run_id].get("meta") != meta:
                summary_meta_mismatches.append(run_id)

    for grp in seeds_by_group:
        seeds_by_group[grp] = sorted(seeds_by_group[grp])

    mbert_max_lengths = {
        rid: ml for rid, ml in sorted(max_length_by_run.items()) if rid.startswith("mbert_large_")
    }
    deberta_max_lengths = {
        rid: ml for rid, ml in sorted(max_length_by_run.items()) if rid.startswith("deberta_large_")
    }
    runs_missing_max_length = sorted(
        rid for rid, ml in max_length_by_run.items() if ml is None
    )
    incomplete_seed_groups = {
        grp: seeds for grp, seeds in sorted(seeds_by_group.items()) if len(seeds) < 3
    }

    manifest_inputs_match: Optional[bool] = None
    manifest_missing: List[str] = []
    manifest_extra: List[str] = []
    if manifest is not None and isinstance(manifest.get("inputs"), dict):
        expected = set(manifest["inputs"].keys())
        observed = {p.name for p in npz_paths}
        manifest_missing = sorted(expected - observed)
        manifest_extra = sorted(observed - expected)
        manifest_inputs_match = (not manifest_missing) and (not manifest_extra)

    checks_ok = (
        len(errors) == 0
        and len(summary_meta_mismatches) == 0
        and (manifest_inputs_match is not False)
    )

    return {
        "n_npz_total": len(npz_paths),
        "n_backbone_npz": len(backbone_files),
        "n_h4_shard_npz": len(h4_shard_files),
        "h4_total_docs_from_metadata": h4_total_docs,
        "manifest_inputs_match": manifest_inputs_match,
        "manifest_missing": manifest_missing,
        "manifest_extra": manifest_extra,
        "summary_meta_mismatches": summary_meta_mismatches,
        "mbert_max_lengths": mbert_max_lengths,
        "deberta_max_lengths": deberta_max_lengths,
        "runs_missing_max_length": runs_missing_max_length,
        "seeds_by_group": dict(sorted(seeds_by_group.items())),
        "incomplete_seed_groups": incomplete_seed_groups,
        "barred_from_raid_ood_runs": sorted(barred_runs),
        "inverted_label_fix_runs": sorted(radar_inverted_fix_runs),
        "errors": errors,
        "files": files_report,
        "checks_ok": bool(checks_ok),
    }


def audit_archived_vs_rerun_and_comparators(
    summary: Dict[str, Any],
    *,
    manifest: Optional[Dict[str, Any]] = None,
    summary_path: Optional[Path] = None,
    primary_run_id: str = PRIMARY_RUN_DEFAULT,
) -> Dict[str, Any]:
    """Document archived-correction state vs new W7 rerun behavior and H2 comparator facts."""
    run = summary["runs"][primary_run_id]
    h3a = run["h3_conformal"]["h3a_esl_fairness"]
    f4_ev = summary["gates"]["P2-F4"]["evidence"]
    f7_ev = summary["gates"]["P2-F7"]["evidence"]

    # 1. P2-F4 paired comparator separation
    has_paired_length = h3a.get("paired_diff_ss_mcp_minus_length_mcp_esl_fpr") is not None
    has_paired_global = h3a.get("paired_diff_ss_mcp_minus_global_esl_fpr") is not None

    # 2. H2 calibrator comparison on primary run (global_tscale fitted on calib_fit only vs others on calib_fit|calib_traj)
    violations: List[str] = []
    h2 = run["h2_survival"]
    h2_calibrators: Dict[str, Any] = {}
    for cname, cv in sorted((h2.get("by_calibrator") or {}).items()):
        oot = cv.get("overall_ood_traj") if isinstance(cv, dict) else None
        h2_calibrators[cname] = {
            "clean_id_ece_db": _extract_finite_float(
                cv, "clean_id_ece_db", path=f"{primary_run_id}.h2.{cname}.clean_id_ece_db", violations=violations
            ),
            "ood_traj_ece_db": _extract_finite_float(
                oot, "ece_db", path=f"{primary_run_id}.h2.{cname}.ood_traj_ece_db", violations=violations
            ),
            "ood_traj_brier": _extract_finite_float(
                oot, "brier", path=f"{primary_run_id}.h2.{cname}.ood_traj_brier", violations=violations
            ),
            "ood_traj_auroc": _extract_finite_float(
                oot, "auroc", path=f"{primary_run_id}.h2.{cname}.ood_traj_auroc", violations=violations
            ),
        }
    rel_ece_vs_temp = _extract_finite_float(
        h2, "rel_ece_vs_temp", path=f"{primary_run_id}.h2.rel_ece_vs_temp", violations=violations
    )
    rel_brier_vs_temp = _extract_finite_float(
        h2, "rel_brier_vs_temp", path=f"{primary_run_id}.h2.rel_brier_vs_temp", violations=violations
    )
    rel_ece_vs_static_qats = _extract_finite_float(
        h2, "rel_ece_vs_static_qats", path=f"{primary_run_id}.h2.rel_ece_vs_static_qats", violations=violations
    )
    clean_ece_drift = _extract_finite_float(
        h2, "clean_ece_drift", path=f"{primary_run_id}.h2.clean_ece_drift", violations=violations
    )

    # 3. Manifest sha256 verification for summary_p2.json
    summary_sha_actual: Optional[str] = None
    summary_sha_matches_manifest: Optional[bool] = None
    if summary_path is not None and summary_path.is_file():
        summary_sha_actual = _file_sha256(summary_path)
        if manifest is not None and isinstance(manifest.get("summary_sha256"), str):
            summary_sha_matches_manifest = summary_sha_actual == manifest["summary_sha256"]

    # 4. Preserved formal decisions
    formal_gates = {
        gid: {
            "status": gdata["status"],
            "reason": gdata.get("reason"),
            "p_raw": gdata.get("p_raw"),
            "p_holm": gdata.get("p_holm"),
        }
        for gid, gdata in sorted(summary["gates"].items())
    }

    return {
        "primary_run_id": primary_run_id,
        "summary_sha256_actual": summary_sha_actual,
        "summary_sha256_matches_manifest": summary_sha_matches_manifest,
        "p2_f4_paired_comparator": {
            "archived_has_paired_diff_vs_length_mcp": has_paired_length,
            "archived_has_paired_diff_vs_global": has_paired_global,
            "archived_p_comparator": f4_ev.get("p_comparator"),
            "archived_p_raw": summary["gates"]["P2-F4"].get("p_raw"),
            "archived_beats_length_mcp": f4_ev.get("beats_length_mcp"),
            "requires_new_w7_rerun_for_length_mcp_p": not has_paired_length,
        },
        "p2_f7_storage_snapshot": {
            "archived_storage_snapshot_commit": f7_ev.get("storage_snapshot_commit"),
            "archived_tracked_results_phase2_bytes": f7_ev.get("tracked_results_phase2_bytes"),
            "archived_tracked_results_phase2_files": f7_ev.get("tracked_results_phase2_files"),
            "archived_storage_limit_bytes": f7_ev.get("storage_limit_bytes"),
            "archived_storage_hygiene_ok": f7_ev.get("storage_hygiene_ok"),
            "archived_storage_hygiene_status": f7_ev.get("storage_hygiene_status"),
        },
        "p2_f7_pytest_receipt": {
            "archived_pytest_verified": f7_ev.get("pytest_verified"),
            "archived_pytest_passed": f7_ev.get("pytest_passed"),
            "archived_pytest_returncode": f7_ev.get("pytest_returncode"),
            "archived_pytest_status": f7_ev.get("pytest_status"),
            "new_w7_rerun_fails_closed_without_explicit_returncode": True,
        },
        "h2_temperature_comparator": {
            "global_tscale_fit_split": "calib_fit_only",
            "other_h2_calibrators_fit_split": "calib_fit_union_calib_traj",
            "rel_ece_vs_temp": rel_ece_vs_temp,
            "rel_brier_vs_temp": rel_brier_vs_temp,
            "rel_ece_vs_static_qats": rel_ece_vs_static_qats,
            "clean_ece_drift": clean_ece_drift,
            "by_calibrator": h2_calibrators,
        },
        "preserved_formal_gates": formal_gates,
        "violations": violations,
        "checks_ok": bool(summary_sha_matches_manifest is not False and not violations),
    }


def audit_p_for_h3_threshold_mismatch(
    summary: Dict[str, Any],
    *,
    primary_run_id: str = PRIMARY_RUN_DEFAULT,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Trace W7's ``p_for_h3`` threshold choice (Global T-scaling ``tau_cal`` vs D-QATS ``tau_dq``).

    In ``experiments/phase2/w7_run_analysis.py``:
      * ``tau_cal`` is calibrated on ``p_tscale[calib_conf]`` (lines 859-860).
      * When H2 is available, ``p_for_h3 = p_dqats`` (line 1123).
      * H3b AURC (lines 1417, 1465, 1484) and Defense Pareto ``ss_wcp`` / ``mahalanobis_ood``
        (lines 1563-1565, 1581-1583) pass ``p_for_h3`` together with ``tau=tau_cal`` (Global T-scaling),
        whereas Defense Pareto ``dqats`` (lines 1520-1521) passes ``p_dqats`` with ``tau=tau_dq``.

    Never assumes a universal direction for corrected AURC; recomputing corrected H3b and Defense
    Pareto AURC requires raw prediction tensors.
    """
    violations: List[str] = []
    runs = summary.get("runs")
    if not isinstance(runs, dict) or not runs:
        violations.append("runs:missing_or_empty")
        return {
            "primary_run_id": primary_run_id,
            "n_runs": 0,
            "violations": violations,
            "checks_ok": False,
        }
    if primary_run_id not in runs:
        violations.append(f"primary_run:{primary_run_id}:missing")

    n_h2_available = 0
    n_p_for_h3_dqats = 0
    n_tau_top_eq_h2_ts = 0
    n_tau_mismatch = 0
    n_tau_dq_gt_ts = 0
    n_tau_dq_lt_ts = 0
    n_dp_mahal_eq_h3b_100 = 0
    n_dp_dq_aurc_lt_h3b_gs = 0
    n_dp_dq_aurc_gt_h3b_gs = 0
    per_run: Dict[str, Any] = {}

    for rid, rdata in sorted(runs.items()):
        if not isinstance(rdata, dict):
            violations.append(f"{rid}:run_entry_not_dict")
            continue

        tau_top, tau_top_unb = _extract_tau_field(
            rdata.get("tau_cal_1pct"),
            path=f"{rid}.tau_cal_1pct",
            violations=violations,
            lo=0.0,
            hi=1.0,
            tol=tol,
        )
        h2 = rdata.get("h2_survival")
        if not isinstance(h2, dict) or not isinstance(h2.get("available"), bool):
            violations.append(f"{rid}.h2_survival.available:missing_or_non_bool")
            continue
        h2_avail = bool(h2["available"])
        if h2_avail:
            n_h2_available += 1
            n_p_for_h3_dqats += 1
        p_for_h3_source = "p_dqats" if h2_avail else "p_tscale"

        tau_ts: Optional[float] = None
        tau_dq: Optional[float] = None
        tau_ts_unb = False
        tau_dq_unb = False
        if h2_avail:
            by_cal = h2.get("by_calibrator")
            if not isinstance(by_cal, dict):
                violations.append(f"{rid}.h2_survival.by_calibrator:missing_or_malformed")
                continue
            ts_cal = by_cal.get("global_tscale")
            dq_cal = by_cal.get("dqats")
            tau_ts, tau_ts_unb = _extract_tau_field(
                ts_cal.get("tau_cal") if isinstance(ts_cal, dict) else None,
                path=f"{rid}.h2.global_tscale.tau_cal",
                violations=violations,
                lo=0.0,
                hi=1.0,
                tol=tol,
            )
            tau_dq, tau_dq_unb = _extract_tau_field(
                dq_cal.get("tau_cal") if isinstance(dq_cal, dict) else None,
                path=f"{rid}.h2.dqats.tau_cal",
                violations=violations,
                lo=0.0,
                hi=1.0,
                tol=tol,
            )
            if tau_top is not None and tau_ts is not None:
                if abs(tau_top - tau_ts) <= tol:
                    n_tau_top_eq_h2_ts += 1
                else:
                    violations.append(
                        f"{rid}:tau_cal_1pct_mismatch_h2_global_tscale:{tau_top}!={tau_ts}"
                    )
            elif tau_top_unb != tau_ts_unb:
                violations.append(f"{rid}:tau_cal_1pct_unbounded_mismatch_h2_global_tscale")

        tau_diff: Optional[float] = None
        abs_tau_diff: Optional[float] = None
        tau_mismatched = False
        if tau_ts is not None and tau_dq is not None:
            tau_diff = tau_dq - tau_ts
            abs_tau_diff = abs(tau_diff)
            if abs_tau_diff > tol:
                tau_mismatched = True
                n_tau_mismatch += 1
                if tau_diff > tol:
                    n_tau_dq_gt_ts += 1
                elif tau_diff < -tol:
                    n_tau_dq_lt_ts += 1

        # Cross-check defense_pareto vs h3b rate_100pct (both evaluate idx_k1_ood)
        dp = rdata.get("defense_pareto")
        h3b_100 = (
            (rdata.get("h3_conformal") or {})
            .get("h3b_shift_coverage", {})
            .get("rate_100pct")
        )
        dp_dq_aurc: Optional[float] = None
        dp_sswcp_aurc: Optional[float] = None
        dp_mahal_aurc: Optional[float] = None
        h3b_gs_aurc: Optional[float] = None
        h3b_sw_aurc: Optional[float] = None
        h3b_mahal_aurc: Optional[float] = None
        dp_mahal_matches: Optional[bool] = None
        dp_dq_minus_h3b_gs: Optional[float] = None

        if not isinstance(dp, dict) or not isinstance(h3b_100, dict):
            violations.append(f"{rid}:defense_pareto_or_h3b_rate_100pct_missing")
        else:
            dp_ops = dp.get("operating_points") or {}
            dp_rc = dp.get("risk_coverage_curves") or {}
            h3b_vars = h3b_100.get("variants") or {}

            dp_n = dp.get("n_eval")
            h3b_n = h3b_100.get("n_stream")
            if not (isinstance(dp_n, int) and not isinstance(dp_n, bool) and dp_n > 0):
                violations.append(f"{rid}.defense_pareto.n_eval:invalid")
            if not (isinstance(h3b_n, int) and not isinstance(h3b_n, bool) and h3b_n > 0):
                violations.append(f"{rid}.h3b.rate_100pct.n_stream:invalid")
            if isinstance(dp_n, int) and isinstance(h3b_n, int) and dp_n != h3b_n:
                violations.append(f"{rid}:defense_pareto_n_eval_mismatch_h3b_100:{dp_n}!={h3b_n}")

            dp_dq_aurc = _extract_finite_float(
                dp_ops.get("dqats"),
                "aurc",
                path=f"{rid}.defense_pareto.dqats.aurc",
                violations=violations,
                lo=0.0,
                hi=1.0,
            )
            dp_sswcp_aurc = _extract_finite_float(
                dp_ops.get("ss_wcp"),
                "aurc",
                path=f"{rid}.defense_pareto.ss_wcp.aurc",
                violations=violations,
                lo=0.0,
                hi=1.0,
            )
            dp_mahal_aurc = _extract_finite_float(
                dp_rc.get("mahalanobis_ood"),
                "aurc",
                path=f"{rid}.defense_pareto.mahalanobis_ood.aurc",
                violations=violations,
                lo=0.0,
                hi=1.0,
            )
            h3b_gs_aurc = _extract_finite_float(
                h3b_vars.get("global_split"),
                "aurc",
                path=f"{rid}.h3b.rate_100pct.global_split.aurc",
                violations=violations,
                lo=0.0,
                hi=1.0,
            )
            h3b_sw_aurc = _extract_finite_float(
                h3b_vars.get("ss_wcp_full"),
                "aurc",
                path=f"{rid}.h3b.rate_100pct.ss_wcp_full.aurc",
                violations=violations,
                lo=0.0,
                hi=1.0,
            )
            h3b_mahal_aurc = _extract_finite_float(
                h3b_100,
                "mahalanobis_ood_aurc",
                path=f"{rid}.h3b.rate_100pct.mahalanobis_ood_aurc",
                violations=violations,
                lo=0.0,
                hi=1.0,
            )

            if dp_mahal_aurc is not None and h3b_mahal_aurc is not None:
                dp_mahal_matches = abs(dp_mahal_aurc - h3b_mahal_aurc) <= tol
                if dp_mahal_matches:
                    n_dp_mahal_eq_h3b_100 += 1
                else:
                    violations.append(
                        f"{rid}:dp_mahal_aurc_mismatch_h3b_100:{dp_mahal_aurc}!={h3b_mahal_aurc}"
                    )
            if dp_dq_aurc is not None and h3b_gs_aurc is not None:
                dp_dq_minus_h3b_gs = dp_dq_aurc - h3b_gs_aurc
                if dp_dq_minus_h3b_gs < -tol:
                    n_dp_dq_aurc_lt_h3b_gs += 1
                elif dp_dq_minus_h3b_gs > tol:
                    n_dp_dq_aurc_gt_h3b_gs += 1

        per_run[rid] = {
            "h2_available": h2_avail,
            "p_for_h3_source": p_for_h3_source,
            "tau_tscale_1pct": tau_ts if tau_ts is not None else tau_top,
            "tau_dqats_1pct": tau_dq,
            "tau_diff_dqats_minus_tscale": tau_diff,
            "abs_tau_diff": abs_tau_diff,
            "tau_mismatched": tau_mismatched,
            "dp_dqats_aurc": dp_dq_aurc,
            "dp_sswcp_aurc": dp_sswcp_aurc,
            "dp_mahalanobis_aurc": dp_mahal_aurc,
            "h3b_100_global_split_aurc": h3b_gs_aurc,
            "h3b_100_ss_wcp_aurc": h3b_sw_aurc,
            "h3b_100_mahalanobis_aurc": h3b_mahal_aurc,
            "dp_mahal_matches_h3b_100": dp_mahal_matches,
            "dp_dqats_minus_h3b_100_global_aurc": dp_dq_minus_h3b_gs,
        }

    comparable = [
        (rid, rec)
        for rid, rec in per_run.items()
        if rec["abs_tau_diff"] is not None
    ]
    min_diff_entry = None
    max_diff_entry = None
    if comparable:
        min_rid, min_rec = min(comparable, key=lambda kv: (kv[1]["abs_tau_diff"], kv[0]))
        max_rid, max_rec = max(comparable, key=lambda kv: (kv[1]["abs_tau_diff"], kv[0]))
        min_diff_entry = {
            "run_id": min_rid,
            "tau_tscale_1pct": min_rec["tau_tscale_1pct"],
            "tau_dqats_1pct": min_rec["tau_dqats_1pct"],
            "tau_diff_dqats_minus_tscale": min_rec["tau_diff_dqats_minus_tscale"],
            "abs_tau_diff": min_rec["abs_tau_diff"],
        }
        max_diff_entry = {
            "run_id": max_rid,
            "tau_tscale_1pct": max_rec["tau_tscale_1pct"],
            "tau_dqats_1pct": max_rec["tau_dqats_1pct"],
            "tau_diff_dqats_minus_tscale": max_rec["tau_diff_dqats_minus_tscale"],
            "abs_tau_diff": max_rec["abs_tau_diff"],
        }

    return {
        "primary_run_id": primary_run_id,
        "n_runs": len(runs),
        "n_h2_available_runs": n_h2_available,
        "n_p_for_h3_is_dqats": n_p_for_h3_dqats,
        "n_tau_cal_matches_h2_tscale": n_tau_top_eq_h2_ts,
        "n_tau_mismatch_runs": n_tau_mismatch,
        "n_tau_dqats_gt_tscale": n_tau_dq_gt_ts,
        "n_tau_dqats_lt_tscale": n_tau_dq_lt_ts,
        "n_dp_mahal_matches_h3b_100_mahal": n_dp_mahal_eq_h3b_100,
        "n_dp_dqats_aurc_lt_h3b_global": n_dp_dq_aurc_lt_h3b_gs,
        "n_dp_dqats_aurc_gt_h3b_global": n_dp_dq_aurc_gt_h3b_gs,
        "min_abs_tau_diff": min_diff_entry,
        "max_abs_tau_diff": max_diff_entry,
        "primary_run": per_run.get(primary_run_id),
        "source_trace": {
            "tau_cal_source": "global_tscale on calib_conf (w7_run_analysis.py:859-860)",
            "p_for_h3_when_h2_available": "p_dqats (w7_run_analysis.py:1123)",
            "h3b_aurc_threshold_passed": "tau_cal (global_tscale) with p_for_h3 (w7_run_analysis.py:1417, 1465, 1484)",
            "defense_pareto_dqats_threshold_passed": "tau_dq (dqats) with p_dqats (w7_run_analysis.py:1520-1521)",
            "defense_pareto_sswcp_and_mahal_threshold_passed": "tau_cal (global_tscale) with p_for_h3 (w7_run_analysis.py:1563-1565, 1581-1583)",
            "corrected_aurc_direction_assumed": False,
            "corrected_aurc_direction_note": (
                "Shifting tau from tau_tscale to tau_dqats can either increase or decrease AURC "
                "depending on score and label distributions; recomputing corrected H3b and defense "
                "Pareto AURC requires raw prediction tensors."
            ),
        },
        "per_run": per_run,
        "violations": violations,
        "checks_ok": bool(len(runs) > 0 and len(violations) == 0),
    }


def audit_length_mcp_variant(
    summary: Dict[str, Any],
    *,
    primary_run_id: str = PRIMARY_RUN_DEFAULT,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Confirm archived ``length_mcp_2505_05084`` is length-binned ``SSWCP``, not forced-binary ``LengthBinnedMCP``.

    Reports observed unbounded/abstention rates alongside FPR across runs without causal attribution.
    """
    violations: List[str] = []
    runs = summary.get("runs")
    if not isinstance(runs, dict) or not runs:
        violations.append("runs:missing_or_empty")
        return {
            "primary_run_id": primary_run_id,
            "n_runs": 0,
            "violations": violations,
            "checks_ok": False,
        }
    if primary_run_id not in runs:
        violations.append(f"primary_run:{primary_run_id}:missing")

    confirmed_h3a_runs = 0
    confirmed_h3b_cells = 0
    n_nonzero_esl_abstain = 0
    n_nonzero_esl_unbounded = 0

    h3a_n_strata_list: List[int] = []
    h3a_human_unb_strata_list: List[int] = []
    h3a_ai_unb_strata_list: List[int] = []
    h3a_either_unb_strata_list: List[int] = []
    h3a_esl_unb_vals: List[float] = []
    h3a_esl_abst_vals: List[float] = []
    h3a_worst_fpr_vals: List[float] = []

    h3b_stream_acc: Dict[str, Dict[str, List[Any]]] = {
        sk: {"n_strata": [], "unb_strata": [], "unb_frac": [], "abstain_rate": []}
        for sk in H3B_STREAMS
    }
    per_run_h3a: Dict[str, Any] = {}
    primary_h3a_comparison: Dict[str, Any] = {}
    primary_h3a_length_strata: Optional[Dict[str, int]] = None

    for rid, rdata in sorted(runs.items()):
        if not isinstance(rdata, dict):
            violations.append(f"{rid}:run_entry_not_dict")
            continue
        h3 = rdata.get("h3_conformal") or {}
        h3a_vars = (h3.get("h3a_esl_fairness") or {}).get("variants")
        if not isinstance(h3a_vars, dict) or "length_mcp_2505_05084" not in h3a_vars:
            violations.append(f"{rid}.h3a.length_mcp_2505_05084:missing")
            continue

        lm = h3a_vars["length_mcp_2505_05084"]
        st = lm.get("summary") if isinstance(lm, dict) else None
        if not isinstance(st, dict):
            violations.append(f"{rid}.h3a.length_mcp.summary:missing")
            continue

        variant_ok = (
            st.get("variant") == "length_binned_mcp"
            and st.get("use_length_mcp") is True
            and st.get("use_style_mondrian") is False
            and st.get("use_density_weights") is False
        )
        if not variant_ok:
            violations.append(f"{rid}.h3a.length_mcp.summary:unexpected_variant_flags")
        alpha_val = _extract_finite_float(
            st, "alpha", path=f"{rid}.h3a.length_mcp.summary.alpha", violations=violations, lo=0.0, hi=1.0
        )
        cc_ha_val = _extract_finite_float(
            st,
            "class_conditional_human_alpha",
            path=f"{rid}.h3a.length_mcp.summary.class_conditional_human_alpha",
            violations=violations,
            lo=0.0,
            hi=1.0,
        )
        if alpha_val is not None and not (0.0 < alpha_val < 1.0):
            violations.append(f"{rid}.h3a.length_mcp.summary.alpha:out_of_open_unit")
        if cc_ha_val is not None and not (0.0 < cc_ha_val < 1.0):
            violations.append(f"{rid}.h3a.length_mcp.summary.class_conditional_human_alpha:out_of_open_unit")

        strata_th = st.get("strata_thresholds")
        n_strata = st.get("n_strata")
        if (
            not isinstance(strata_th, dict)
            or not isinstance(n_strata, int)
            or isinstance(n_strata, bool)
            or n_strata != len(strata_th)
            or n_strata <= 0
        ):
            violations.append(f"{rid}.h3a.length_mcp.strata_thresholds:invalid_or_count_mismatch")
            n_hum_unb = 0
            n_ai_unb = 0
            n_either_unb = 0
        else:
            n_hum_unb = 0
            n_ai_unb = 0
            n_either_unb = 0
            for sid, srec in sorted(strata_th.items()):
                if not isinstance(srec, dict):
                    violations.append(f"{rid}.h3a.length_mcp.strata.{sid}:malformed")
                    continue
                _, h_unb = _extract_tau_field(
                    srec.get("human"),
                    path=f"{rid}.h3a.length_mcp.strata.{sid}.human",
                    violations=violations,
                )
                _, a_unb = _extract_tau_field(
                    srec.get("ai"),
                    path=f"{rid}.h3a.length_mcp.strata.{sid}.ai",
                    violations=violations,
                )
                if h_unb:
                    n_hum_unb += 1
                if a_unb:
                    n_ai_unb += 1
                if h_unb or a_unb:
                    n_either_unb += 1
            h3a_n_strata_list.append(n_strata)
            h3a_human_unb_strata_list.append(n_hum_unb)
            h3a_ai_unb_strata_list.append(n_ai_unb)
            h3a_either_unb_strata_list.append(n_either_unb)

        lm_fpr = _extract_finite_float(
            lm, "worst_esl_fpr", path=f"{rid}.h3a.length_mcp.worst_esl_fpr", violations=violations, lo=0.0, hi=1.0
        )
        lm_abst = _extract_finite_float(
            lm, "esl_abstain_rate", path=f"{rid}.h3a.length_mcp.esl_abstain_rate", violations=violations, lo=0.0, hi=1.0
        )
        lm_unb = _extract_finite_float(
            lm, "esl_unbounded_frac", path=f"{rid}.h3a.length_mcp.esl_unbounded_frac", violations=violations, lo=0.0, hi=1.0
        )
        lm_guard_unb = _extract_finite_float(
            lm.get("p0_1_guard"),
            "esl_unbounded_frac",
            path=f"{rid}.h3a.length_mcp.p0_1_guard.esl_unbounded_frac",
            violations=violations,
            lo=0.0,
            hi=1.0,
        )
        if lm_unb is not None and lm_guard_unb is not None and abs(lm_unb - lm_guard_unb) > tol:
            violations.append(
                f"{rid}.h3a.length_mcp:esl_unbounded_frac_guard_mismatch:{lm_unb}!={lm_guard_unb}"
            )
        lm_neg_fpr = _extract_finite_float(
            lm, "neg_ctrl_fpr", path=f"{rid}.h3a.length_mcp.neg_ctrl_fpr", violations=violations, lo=0.0, hi=1.0
        )
        lm_neg_abst = _extract_finite_float(
            lm,
            "neg_ctrl_abstain_rate",
            path=f"{rid}.h3a.length_mcp.neg_ctrl_abstain_rate",
            violations=violations,
            lo=0.0,
            hi=1.0,
        )
        lm_ai_tpr = _extract_finite_float(
            lm, "clean_ai_tpr", path=f"{rid}.h3a.length_mcp.clean_ai_tpr", violations=violations, lo=0.0, hi=1.0
        )
        lm_ai_abst = _extract_finite_float(
            lm,
            "clean_ai_abstain_rate",
            path=f"{rid}.h3a.length_mcp.clean_ai_abstain_rate",
            violations=violations,
            lo=0.0,
            hi=1.0,
        )

        if variant_ok and cc_ha_val is not None:
            confirmed_h3a_runs += 1
        if lm_abst is not None:
            h3a_esl_abst_vals.append(lm_abst)
            if lm_abst > tol:
                n_nonzero_esl_abstain += 1
        if lm_unb is not None:
            h3a_esl_unb_vals.append(lm_unb)
            if lm_unb > tol:
                n_nonzero_esl_unbounded += 1
        if lm_fpr is not None:
            h3a_worst_fpr_vals.append(lm_fpr)

        # Side-by-side observed H3a metrics for SS-MCP and SS-WCP (and all 5 variants on primary run)
        run_h3a_entry: Dict[str, Any] = {
            "length_mcp_2505_05084": {
                "worst_esl_group": lm.get("worst_esl_group"),
                "worst_esl_fpr": lm_fpr,
                "esl_abstain_rate": lm_abst,
                "esl_unbounded_frac": lm_unb,
                "neg_ctrl_fpr": lm_neg_fpr,
                "neg_ctrl_abstain_rate": lm_neg_abst,
                "clean_ai_tpr": lm_ai_tpr,
                "clean_ai_abstain_rate": lm_ai_abst,
            }
        }
        for peer in ("ss_mcp_h3a", "ss_wcp_full"):
            pv = h3a_vars.get(peer)
            run_h3a_entry[peer] = {
                "worst_esl_group": pv.get("worst_esl_group") if isinstance(pv, dict) else None,
                "worst_esl_fpr": _extract_finite_float(
                    pv, "worst_esl_fpr", path=f"{rid}.h3a.{peer}.worst_esl_fpr", violations=violations, lo=0.0, hi=1.0
                ),
                "esl_abstain_rate": _extract_finite_float(
                    pv, "esl_abstain_rate", path=f"{rid}.h3a.{peer}.esl_abstain_rate", violations=violations, lo=0.0, hi=1.0
                ),
                "esl_unbounded_frac": _extract_finite_float(
                    pv, "esl_unbounded_frac", path=f"{rid}.h3a.{peer}.esl_unbounded_frac", violations=violations, lo=0.0, hi=1.0
                ),
            }
        per_run_h3a[rid] = run_h3a_entry

        if rid == primary_run_id:
            if isinstance(n_strata, int) and not isinstance(n_strata, bool):
                primary_h3a_length_strata = {
                    "n_strata": n_strata,
                    "n_human_unbounded_strata": n_hum_unb,
                    "n_ai_unbounded_strata": n_ai_unb,
                    "n_either_unbounded_strata": n_either_unb,
                }
            for vn in ALL_H3B_VARIANTS:
                vd = h3a_vars.get(vn)
                vst = vd.get("summary") if isinstance(vd, dict) else None
                primary_h3a_comparison[vn] = {
                    "sswcp_variant": vst.get("variant") if isinstance(vst, dict) else None,
                    "n_strata": vst.get("n_strata") if isinstance(vst, dict) else None,
                    "worst_esl_group": vd.get("worst_esl_group") if isinstance(vd, dict) else None,
                    "worst_esl_fpr": _extract_finite_float(
                        vd, "worst_esl_fpr", path=f"{rid}.h3a.{vn}.worst_esl_fpr", violations=violations, lo=0.0, hi=1.0
                    ),
                    "esl_abstain_rate": _extract_finite_float(
                        vd, "esl_abstain_rate", path=f"{rid}.h3a.{vn}.esl_abstain_rate", violations=violations, lo=0.0, hi=1.0
                    ),
                    "esl_unbounded_frac": _extract_finite_float(
                        vd, "esl_unbounded_frac", path=f"{rid}.h3a.{vn}.esl_unbounded_frac", violations=violations, lo=0.0, hi=1.0
                    ),
                    "neg_ctrl_fpr": _extract_finite_float(
                        vd, "neg_ctrl_fpr", path=f"{rid}.h3a.{vn}.neg_ctrl_fpr", violations=violations, lo=0.0, hi=1.0
                    ),
                    "neg_ctrl_abstain_rate": _extract_finite_float(
                        vd, "neg_ctrl_abstain_rate", path=f"{rid}.h3a.{vn}.neg_ctrl_abstain_rate", violations=violations, lo=0.0, hi=1.0
                    ),
                    "clean_ai_tpr": _extract_finite_float(
                        vd, "clean_ai_tpr", path=f"{rid}.h3a.{vn}.clean_ai_tpr", violations=violations, lo=0.0, hi=1.0
                    ),
                    "clean_ai_abstain_rate": _extract_finite_float(
                        vd, "clean_ai_abstain_rate", path=f"{rid}.h3a.{vn}.clean_ai_abstain_rate", violations=violations, lo=0.0, hi=1.0
                    ),
                }

        # Also verify H3b length_mcp_2505_05084 uses SSWCP length_binned_mcp (symmetric mode)
        h3b = h3.get("h3b_shift_coverage") or {}
        for sk in H3B_STREAMS:
            sc = h3b.get(sk)
            lmb = (sc.get("variants") or {}).get("length_mcp_2505_05084") if isinstance(sc, dict) else None
            stb = lmb.get("structure") if isinstance(lmb, dict) else None
            if not isinstance(lmb, dict) or not isinstance(stb, dict):
                violations.append(f"{rid}.h3b.{sk}.length_mcp_2505_05084:missing")
                continue
            b_ok = (
                stb.get("variant") == "length_binned_mcp"
                and stb.get("use_length_mcp") is True
                and stb.get("use_style_mondrian") is False
                and stb.get("use_density_weights") is False
                and stb.get("class_conditional_human_alpha") is None
            )
            if not b_ok:
                violations.append(f"{rid}.h3b.{sk}.length_mcp.structure:unexpected_variant_flags")
            else:
                confirmed_h3b_cells += 1
            b_unb = _extract_finite_float(
                lmb, "unbounded_frac", path=f"{rid}.h3b.{sk}.length_mcp.unbounded_frac", violations=violations, lo=0.0, hi=1.0
            )
            b_abst = _extract_finite_float(
                lmb, "abstain_rate", path=f"{rid}.h3b.{sk}.length_mcp.abstain_rate", violations=violations, lo=0.0, hi=1.0
            )
            b_sth = stb.get("strata_thresholds")
            b_n_strata = stb.get("n_strata")
            if (
                isinstance(b_sth, dict)
                and isinstance(b_n_strata, int)
                and not isinstance(b_n_strata, bool)
                and b_n_strata == len(b_sth)
            ):
                b_unb_strata = 0
                for sid, srec in sorted(b_sth.items()):
                    _, s_unb = _extract_tau_field(
                        srec,
                        path=f"{rid}.h3b.{sk}.length_mcp.strata.{sid}",
                        violations=violations,
                    )
                    if s_unb:
                        b_unb_strata += 1
                h3b_stream_acc[sk]["n_strata"].append(b_n_strata)
                h3b_stream_acc[sk]["unb_strata"].append(b_unb_strata)
            else:
                violations.append(f"{rid}.h3b.{sk}.length_mcp.strata_thresholds:invalid_or_count_mismatch")
            if b_unb is not None:
                h3b_stream_acc[sk]["unb_frac"].append(b_unb)
            if b_abst is not None:
                h3b_stream_acc[sk]["abstain_rate"].append(b_abst)

    h3b_summary_by_stream: Dict[str, Any] = {}
    for sk in H3B_STREAMS:
        acc = h3b_stream_acc[sk]
        h3b_summary_by_stream[sk] = {
            "n_strata_unique": sorted(set(acc["n_strata"])),
            "unbounded_strata_unique": sorted(set(acc["unb_strata"])),
            "unbounded_frac_min": min(acc["unb_frac"]) if acc["unb_frac"] else None,
            "unbounded_frac_max": max(acc["unb_frac"]) if acc["unb_frac"] else None,
            "abstain_rate_min": min(acc["abstain_rate"]) if acc["abstain_rate"] else None,
            "abstain_rate_max": max(acc["abstain_rate"]) if acc["abstain_rate"] else None,
        }

    confirmed_not_standalone = bool(
        len(runs) > 0
        and confirmed_h3a_runs == len(runs)
        and confirmed_h3b_cells == len(runs) * len(H3B_STREAMS)
        and n_nonzero_esl_abstain == len(runs)
        and not violations
    )

    return {
        "primary_run_id": primary_run_id,
        "n_runs": len(runs),
        "confirmed_sswcp_length_binned_h3a_runs": confirmed_h3a_runs,
        "confirmed_sswcp_length_binned_h3b_cells": confirmed_h3b_cells,
        "n_runs_with_nonzero_esl_abstain": n_nonzero_esl_abstain,
        "n_runs_with_nonzero_esl_unbounded": n_nonzero_esl_unbounded,
        "confirmed_not_standalone_forced_binary": confirmed_not_standalone,
        "source_trace": {
            "w7_instantiation": "SSWCP(use_length_mcp=True, use_style_mondrian=False, use_density_weights=False) via CONFORMAL_ABLATIONS (w7_run_analysis.py:90-93, 572-595, 1177-1217, 1430-1460)",
            "standalone_class_unused_by_w7": "LengthBinnedMCP(human_only=True) in src/parsec/shift_conformal.py:572-681 outputs forced binary predictions with abstain=0 and is never imported or called by w7_run_analysis.py",
        },
        "h3a_length_mcp_summary": {
            "n_strata_unique": sorted(set(h3a_n_strata_list)),
            "human_unbounded_strata_unique": sorted(set(h3a_human_unb_strata_list)),
            "ai_unbounded_strata_unique": sorted(set(h3a_ai_unb_strata_list)),
            "either_unbounded_strata_unique": sorted(set(h3a_either_unb_strata_list)),
            "esl_unbounded_frac_min": min(h3a_esl_unb_vals) if h3a_esl_unb_vals else None,
            "esl_unbounded_frac_max": max(h3a_esl_unb_vals) if h3a_esl_unb_vals else None,
            "esl_abstain_rate_min": min(h3a_esl_abst_vals) if h3a_esl_abst_vals else None,
            "esl_abstain_rate_max": max(h3a_esl_abst_vals) if h3a_esl_abst_vals else None,
            "worst_esl_fpr_min": min(h3a_worst_fpr_vals) if h3a_worst_fpr_vals else None,
            "worst_esl_fpr_max": max(h3a_worst_fpr_vals) if h3a_worst_fpr_vals else None,
        },
        "h3b_length_mcp_summary_by_stream": h3b_summary_by_stream,
        "primary_h3a_length_mcp_strata": primary_h3a_length_strata,
        "primary_h3a_comparison": primary_h3a_comparison,
        "per_run_h3a": per_run_h3a,
        "causal_attribution_note": (
            "Observed esl_unbounded_frac, esl_abstain_rate, and worst_esl_fpr are reported jointly "
            "without causal attribution; offline archive metadata cannot decompose how much of any "
            "FPR difference arises from unbounded-stratum abstention versus finite-bin calibration."
        ),
        "violations": violations,
        "checks_ok": bool(len(runs) > 0 and len(violations) == 0),
    }


def audit_barber_tv_diagnostic(
    summary: Dict[str, Any],
    *,
    primary_run_id: str = PRIMARY_RUN_DEFAULT,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Document what ``barber_tv_bound`` computes and count H3b shortfall > ``tv_bound`` cells.

    Separates all H3b cells (285), density-weighted cells (114), and unweighted cells (171, where
    ``w_conf = 1`` makes ``barber_tv_bound(w_conf) == 0.0`` identically) without false theory claims.
    """
    violations: List[str] = []
    runs = summary.get("runs")
    if not isinstance(runs, dict) or not runs:
        violations.append("runs:missing_or_empty")
        return {
            "primary_run_id": primary_run_id,
            "total_cells": 0,
            "violations": violations,
            "checks_ok": False,
        }
    if primary_run_id not in runs:
        violations.append(f"primary_run:{primary_run_id}:missing")

    total_cells = 0
    valid_cells = 0
    weighted_cells = 0
    unweighted_cells = 0
    exceed_all = 0
    exceed_weighted = 0
    exceed_unweighted = 0
    pos_sf_all = 0
    pos_sf_weighted = 0
    pos_sf_unweighted = 0

    by_variant_acc: Dict[str, Dict[str, Any]] = {
        vn: {
            "total_cells": 0,
            "use_density_weights_values": set(),
            "exceed_cells": 0,
            "positive_shortfall_cells": 0,
            "tv_vals": [],
            "sf_vals": [],
            "margin_vals": [],
        }
        for vn in ALL_H3B_VARIANTS
    }
    by_stream_acc: Dict[str, Dict[str, Any]] = {
        sk: {
            "total_cells": 0,
            "weighted_cells": 0,
            "unweighted_cells": 0,
            "exceed_all_cells": 0,
            "exceed_weighted_cells": 0,
            "exceed_unweighted_cells": 0,
            "weighted_margins": [],
        }
        for sk in H3B_STREAMS
    }
    weighted_closest: Optional[Dict[str, Any]] = None
    primary_detail: Dict[str, Dict[str, Any]] = {}

    for rid, rdata in sorted(runs.items()):
        if not isinstance(rdata, dict):
            violations.append(f"{rid}:run_entry_not_dict")
            continue
        h3b = (rdata.get("h3_conformal") or {}).get("h3b_shift_coverage")
        if not isinstance(h3b, dict):
            violations.append(f"{rid}.h3b_shift_coverage:missing")
            continue
        for sk in H3B_STREAMS:
            sc = h3b.get(sk)
            variants = sc.get("variants") if isinstance(sc, dict) else None
            if not isinstance(variants, dict):
                violations.append(f"{rid}.h3b.{sk}.variants:missing")
                continue
            for vn in ALL_H3B_VARIANTS:
                total_cells += 1
                vd = variants.get(vn)
                st = vd.get("structure") if isinstance(vd, dict) else None
                if not isinstance(vd, dict) or not isinstance(st, dict):
                    violations.append(f"{rid}.h3b.{sk}.{vn}:missing_variant_or_structure")
                    continue

                cov = _extract_finite_float(
                    vd, "coverage", path=f"{rid}.h3b.{sk}.{vn}.coverage", violations=violations, lo=0.0, hi=1.0
                )
                tv = _extract_finite_float(
                    vd, "tv_bound", path=f"{rid}.h3b.{sk}.{vn}.tv_bound", violations=violations, lo=0.0, hi=1.0
                )
                st_tv = _extract_finite_float(
                    st, "tv_bound", path=f"{rid}.h3b.{sk}.{vn}.structure.tv_bound", violations=violations, lo=0.0, hi=1.0
                )
                alpha = _extract_finite_float(
                    st, "alpha", path=f"{rid}.h3b.{sk}.{vn}.structure.alpha", violations=violations, lo=0.0, hi=1.0
                )
                n_eff = _extract_finite_float(
                    vd, "n_eff", path=f"{rid}.h3b.{sk}.{vn}.n_eff", violations=violations, lo=0.0
                )
                n_eff_ratio = _extract_finite_float(
                    vd, "n_eff_ratio", path=f"{rid}.h3b.{sk}.{vn}.n_eff_ratio", violations=violations, lo=0.0, hi=1.0
                )
                use_dw = st.get("use_density_weights")
                if not isinstance(use_dw, bool):
                    violations.append(f"{rid}.h3b.{sk}.{vn}.structure.use_density_weights:non_bool")
                    continue
                if alpha is not None and not (0.0 < alpha < 1.0):
                    violations.append(f"{rid}.h3b.{sk}.{vn}.structure.alpha:out_of_open_unit")
                    continue
                if n_eff is not None and n_eff <= 0.0:
                    violations.append(f"{rid}.h3b.{sk}.{vn}.n_eff:non_positive")
                if n_eff_ratio is not None and n_eff_ratio <= 0.0:
                    violations.append(f"{rid}.h3b.{sk}.{vn}.n_eff_ratio:non_positive")

                if tv is not None and st_tv is not None and abs(tv - st_tv) > tol:
                    violations.append(f"{rid}.h3b.{sk}.{vn}:tv_bound_structure_mismatch:{tv}!={st_tv}")

                if any(x is None for x in (cov, tv, st_tv, alpha, n_eff, n_eff_ratio)):
                    continue

                if not use_dw:
                    if abs(tv) > tol:
                        violations.append(f"{rid}.h3b.{sk}.{vn}:unweighted_nonzero_tv_bound:{tv}")
                    if abs(n_eff_ratio - 1.0) > tol:
                        violations.append(f"{rid}.h3b.{sk}.{vn}:unweighted_n_eff_ratio_not_one:{n_eff_ratio}")

                valid_cells += 1
                target_cov = 1.0 - alpha
                shortfall = target_cov - cov
                margin = shortfall - tv
                exceeds = shortfall > tv + tol
                pos_sf = shortfall > tol

                if use_dw:
                    weighted_cells += 1
                    if exceeds:
                        exceed_weighted += 1
                    if pos_sf:
                        pos_sf_weighted += 1
                    by_stream_acc[sk]["weighted_cells"] += 1
                    if exceeds:
                        by_stream_acc[sk]["exceed_weighted_cells"] += 1
                    by_stream_acc[sk]["weighted_margins"].append(margin)
                    cand = {
                        "run_id": rid,
                        "stream": sk,
                        "variant": vn,
                        "target_coverage": target_cov,
                        "coverage": cov,
                        "shortfall": shortfall,
                        "tv_bound": tv,
                        "shortfall_minus_tv": margin,
                        "n_eff_ratio": n_eff_ratio,
                    }
                    if weighted_closest is None or margin > weighted_closest["shortfall_minus_tv"]:
                        weighted_closest = cand
                else:
                    unweighted_cells += 1
                    if exceeds:
                        exceed_unweighted += 1
                    if pos_sf:
                        pos_sf_unweighted += 1
                    by_stream_acc[sk]["unweighted_cells"] += 1
                    if exceeds:
                        by_stream_acc[sk]["exceed_unweighted_cells"] += 1

                if exceeds:
                    exceed_all += 1
                    by_stream_acc[sk]["exceed_all_cells"] += 1
                if pos_sf:
                    pos_sf_all += 1
                by_stream_acc[sk]["total_cells"] += 1

                vacc = by_variant_acc[vn]
                vacc["total_cells"] += 1
                vacc["use_density_weights_values"].add(use_dw)
                if exceeds:
                    vacc["exceed_cells"] += 1
                if pos_sf:
                    vacc["positive_shortfall_cells"] += 1
                vacc["tv_vals"].append(tv)
                vacc["sf_vals"].append(shortfall)
                vacc["margin_vals"].append(margin)

                if rid == primary_run_id:
                    primary_detail.setdefault(sk, {})[vn] = {
                        "use_density_weights": use_dw,
                        "target_coverage": target_cov,
                        "coverage": cov,
                        "shortfall": shortfall,
                        "tv_bound": tv,
                        "shortfall_minus_tv": margin,
                        "exceeds_tv": bool(exceeds),
                        "n_eff": n_eff,
                        "n_eff_ratio": n_eff_ratio,
                    }

    by_variant: Dict[str, Any] = {}
    for vn in ALL_H3B_VARIANTS:
        vacc = by_variant_acc[vn]
        dw_vals = sorted(vacc["use_density_weights_values"])
        by_variant[vn] = {
            "total_cells": vacc["total_cells"],
            "use_density_weights": dw_vals[0] if len(dw_vals) == 1 else dw_vals,
            "exceed_cells": vacc["exceed_cells"],
            "positive_shortfall_cells": vacc["positive_shortfall_cells"],
            "tv_bound_min": min(vacc["tv_vals"]) if vacc["tv_vals"] else None,
            "tv_bound_max": max(vacc["tv_vals"]) if vacc["tv_vals"] else None,
            "shortfall_min": min(vacc["sf_vals"]) if vacc["sf_vals"] else None,
            "shortfall_max": max(vacc["sf_vals"]) if vacc["sf_vals"] else None,
            "max_shortfall_minus_tv": max(vacc["margin_vals"]) if vacc["margin_vals"] else None,
        }

    by_stream: Dict[str, Any] = {}
    for sk in H3B_STREAMS:
        sacc = by_stream_acc[sk]
        by_stream[sk] = {
            "total_cells": sacc["total_cells"],
            "weighted_cells": sacc["weighted_cells"],
            "unweighted_cells": sacc["unweighted_cells"],
            "exceed_all_cells": sacc["exceed_all_cells"],
            "exceed_weighted_cells": sacc["exceed_weighted_cells"],
            "exceed_unweighted_cells": sacc["exceed_unweighted_cells"],
            "weighted_max_shortfall_minus_tv": (
                max(sacc["weighted_margins"]) if sacc["weighted_margins"] else None
            ),
        }

    return {
        "primary_run_id": primary_run_id,
        "formula_summary": {
            "code_expression": "0.5 * mean(|(w / sum(w)) * n - 1|)",
            "equivalent_expression": "0.5 * sum(|w_i / sum(w) - 1/n|) = TV(P_hat_w, Unif({1, ..., n}))",
            "weights_evaluated_on": (
                "calib_conf (w_conf = ones(n) for unweighted variants; clipped [1/w_max, w_max] "
                "density-ratio predictions for weighted variants; shift_conformal.py:125-136, 959, 968)"
            ),
            "is_formal_barber_exchangeability_bound": False,
            "note": (
                "Empirical calibration-weight dispersion diagnostic only; equals 0.0 identically "
                "for unweighted variants regardless of actual distribution shift, and does not "
                "provide a formal finite-sample lower bound on target coverage."
            ),
        },
        "total_cells": total_cells,
        "valid_cells": valid_cells,
        "weighted_cells": weighted_cells,
        "unweighted_cells": unweighted_cells,
        "exceed_all_cells": exceed_all,
        "exceed_all_rate": (exceed_all / total_cells) if total_cells > 0 else None,
        "exceed_weighted_cells": exceed_weighted,
        "exceed_weighted_rate": (exceed_weighted / weighted_cells) if weighted_cells > 0 else None,
        "exceed_unweighted_cells": exceed_unweighted,
        "exceed_unweighted_rate": (exceed_unweighted / unweighted_cells) if unweighted_cells > 0 else None,
        "positive_shortfall_all_cells": pos_sf_all,
        "positive_shortfall_weighted_cells": pos_sf_weighted,
        "positive_shortfall_unweighted_cells": pos_sf_unweighted,
        "by_variant": by_variant,
        "by_stream": by_stream,
        "weighted_closest_to_tv": weighted_closest,
        "primary_detail": primary_detail,
        "violations": violations,
        "checks_ok": bool(total_cells > 0 and valid_cells == total_cells and len(violations) == 0),
    }


def run_archive_audit(
    *,
    repo_root: Path = REPO_ROOT_DEFAULT,
    summary_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    pred_dir: Optional[Path] = None,
    primary_run_id: str = PRIMARY_RUN_DEFAULT,
) -> Dict[str, Any]:
    """Run all read-only Phase 2 archive audit checks and return a structured report."""
    root = Path(repo_root)
    sum_p = Path(summary_path) if summary_path is not None else root / "results" / "phase2" / "summary_p2.json"
    man_p = Path(manifest_path) if manifest_path is not None else root / "results" / "phase2" / "manifest_p2.json"
    prd_p = Path(pred_dir) if pred_dir is not None else root / "results" / "phase2" / "predictions"

    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    manifest = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else None

    aurc = audit_aurc_attribution(summary, primary_run_id=primary_run_id)
    set_decomp = audit_binary_set_decomposition(summary, primary_run_id=primary_run_id)
    h4_dir = audit_h4_direction(summary)
    k1_fb = audit_k1_fallback(summary)
    npz_meta = audit_npz_metadata_only(prd_p, manifest=manifest, summary=summary)
    boundaries = audit_archived_vs_rerun_and_comparators(
        summary,
        manifest=manifest,
        summary_path=sum_p,
        primary_run_id=primary_run_id,
    )
    tau_mismatch = audit_p_for_h3_threshold_mismatch(summary, primary_run_id=primary_run_id)
    length_mcp = audit_length_mcp_variant(summary, primary_run_id=primary_run_id)
    barber_tv = audit_barber_tv_diagnostic(summary, primary_run_id=primary_run_id)

    # A partial inspection without a verifiable inventory is not a clean archive.
    all_ok = (
        boundaries["summary_sha256_matches_manifest"] is True
        and npz_meta["manifest_inputs_match"] is True
        and npz_meta["n_npz_total"] > 0
        and all(
            sec["checks_ok"]
            for sec in (
                aurc,
                set_decomp,
                h4_dir,
                k1_fb,
                npz_meta,
                boundaries,
                tau_mismatch,
                length_mcp,
                barber_tv,
            )
        )
    )
    return {
        "contract": "parsec-phase2-archive-audit-v1",
        "read_only": True,
        "primary_run_id": primary_run_id,
        "all_checks_ok": bool(all_ok),
        "aurc_attribution": aurc,
        "binary_set_decomposition": set_decomp,
        "h4_direction": h4_dir,
        "k1_fallback": k1_fb,
        "npz_metadata_only": npz_meta,
        "archived_vs_rerun_and_comparators": boundaries,
        "p_for_h3_threshold_mismatch": tau_mismatch,
        "length_mcp_variant": length_mcp,
        "barber_tv_diagnostic": barber_tv,
    }


def _fmt_num(val: Any, spec: str = ".6f") -> str:
    if _is_finite_number(val):
        return format(float(val), spec)
    return "N/A"


def format_text_report(report: Dict[str, Any]) -> str:
    """Format a compact human-readable audit summary for terminal inspection."""
    aurc_100 = report["aurc_attribution"]["primary_streams"]["rate_100pct"]
    sd = report["binary_set_decomposition"]
    h4 = report["h4_direction"]
    k1 = report["k1_fallback"]
    nm = report["npz_metadata_only"]
    bd = report["archived_vs_rerun_and_comparators"]
    tm = report["p_for_h3_threshold_mismatch"]
    lm = report["length_mcp_variant"]
    tv = report["barber_tv_diagnostic"]
    tm_pr = tm.get("primary_run") or {}
    tm_max = tm.get("max_abs_tau_diff") or {}
    lm_pr = (lm.get("primary_h3a_comparison") or {}).get("length_mcp_2505_05084") or {}

    lines = [
        f"PARSEC Phase 2 Archive Audit ({report['contract']})",
        f"  all_checks_ok : {report['all_checks_ok']}",
        f"  primary_run   : {report['primary_run_id']}",
        f"  summary_sha256: {bd['summary_sha256_actual']} (manifest_match={bd['summary_sha256_matches_manifest']})",
        "",
        "[1] AURC Attribution (100% shift, primary run)",
        f"  mahalanobis_aurc : {_fmt_num(aurc_100['mahalanobis_ood_aurc'])}",
        f"  ss_wcp_full_aurc : {_fmt_num(aurc_100['variants']['ss_wcp_full']['aurc'])}",
        f"  global_split_aurc: {_fmt_num(aurc_100['variants']['global_split']['aurc'])}",
        f"  4-variant tie    : {aurc_100['four_variant_tie']} (max_spread={_fmt_num(aurc_100['four_variant_max_spread'], '.2e')})",
        f"  rel vs mahal     : {_fmt_num(aurc_100['variants']['ss_wcp_full']['rel_gain_vs_mahalanobis'], '+.6f')}",
        f"  inc vs global    : {_fmt_num(aurc_100['ss_wcp_incremental_gain_vs_global_rel'], '+.6f')}",
        "",
        "[2] Binary Conformal Set Decomposition",
        f"  cells valid      : {sd['valid_cells']}/{sd['total_cells']} (invalid={len(sd['invalid_cells'])})",
        f"  primary 4-var p2 : all_empty_abstention={sd['primary_four_variants_all_empty_abstention']}",
        "",
        "[3] H4 Direction & P2-F6",
        f"  para_ece base/vel: {_fmt_num(h4['para_ece_base'])} -> {_fmt_num(h4['para_ece_vel'])} (diff={_fmt_num(h4['diff_vel_minus_base'], '+.6f')}, 95% CI={h4['ci_95_vel_minus_base']})",
        f"  p_greater/p_less : {_fmt_num(h4['p_greater_vel_worse'])} / {_fmt_num(h4['p_less_vel_better'])} (p_two_sided={_fmt_num(h4['p_two_sided'])})",
        f"  gate / holm      : status={h4['gate_status']} reason={h4['gate_reason']} holm_reject={h4['holm_gate_family_reject']}",
        "",
        "[4] K=1 Fallback",
        f"  guarded fits     : {k1['fallback_to_k1_instances']}/{k1['total_guard_instances']} fallback_to_k1 (universal={k1['universal_k1_fallback']})",
        f"  candidate eff_k  : {k1['candidate_effective_k_unique']}",
        "",
        "[5] 23 NPZ Metadata-Only Audit (allow_pickle=False)",
        f"  npz counts       : total={nm['n_npz_total']} (backbone={nm['n_backbone_npz']}, h4_shards={nm['n_h4_shard_npz']}, h4_docs={nm['h4_total_docs_from_metadata']})",
        f"  manifest match   : {nm['manifest_inputs_match']}",
        f"  mbert max_length : {nm['mbert_max_lengths']}",
        f"  incomplete seeds : {nm['incomplete_seed_groups']}",
        "",
        "[6] Archived Correction vs New W7 Rerun",
        f"  P2-F4 p_comp     : {bd['p2_f4_paired_comparator']['archived_p_comparator']} (has_length_paired={bd['p2_f4_paired_comparator']['archived_has_paired_diff_vs_length_mcp']})",
        f"  P2-F7 storage    : commit={bd['p2_f7_storage_snapshot']['archived_storage_snapshot_commit']} bytes={bd['p2_f7_storage_snapshot']['archived_tracked_results_phase2_bytes']} limit={bd['p2_f7_storage_snapshot']['archived_storage_limit_bytes']}",
        f"  P2-F7 pytest     : verified={bd['p2_f7_pytest_receipt']['archived_pytest_verified']} rc={bd['p2_f7_pytest_receipt']['archived_pytest_returncode']}",
        "",
        "[7] p_for_h3 Threshold Mismatch (Global T-scaling tau_cal vs D-QATS tau_dq)",
        f"  runs mismatched  : {tm['n_tau_mismatch_runs']}/{tm['n_runs']} (tau_dq>tau_ts={tm['n_tau_dqats_gt_tscale']}, tau_dq<tau_ts={tm['n_tau_dqats_lt_tscale']})",
        f"  primary tau diff : ts={_fmt_num(tm_pr.get('tau_tscale_1pct'))} dq={_fmt_num(tm_pr.get('tau_dqats_1pct'))} diff={_fmt_num(tm_pr.get('tau_diff_dqats_minus_tscale'), '+.6f')}",
        f"  max |tau diff|   : {tm_max.get('run_id')} diff={_fmt_num(tm_max.get('tau_diff_dqats_minus_tscale'), '+.6f')}",
        f"  dp_dq vs h3b_gs  : lower={tm['n_dp_dqats_aurc_lt_h3b_global']}, higher={tm['n_dp_dqats_aurc_gt_h3b_global']} (direction_assumed=False)",
        "",
        "[8] length_mcp_2505_05084 Variant Implementation (SSWCP vs Standalone LengthBinnedMCP)",
        f"  confirmed SSWCP  : h3a={lm['confirmed_sswcp_length_binned_h3a_runs']}/{lm['n_runs']} h3b={lm['confirmed_sswcp_length_binned_h3b_cells']}/{lm['n_runs'] * len(H3B_STREAMS)} not_forced_binary={lm['confirmed_not_standalone_forced_binary']}",
        f"  primary H3a obs  : worst_esl_fpr={_fmt_num(lm_pr.get('worst_esl_fpr'))} abstain={_fmt_num(lm_pr.get('esl_abstain_rate'))} unbounded={_fmt_num(lm_pr.get('esl_unbounded_frac'))} strata={lm.get('primary_h3a_length_mcp_strata')}",
        "",
        "[9] barber_tv_bound Empirical Weight Diagnostic (H3b Shortfall vs tv_bound)",
        f"  all cells exceed : {tv['exceed_all_cells']}/{tv['total_cells']} (weighted={tv['exceed_weighted_cells']}/{tv['weighted_cells']}, unweighted={tv['exceed_unweighted_cells']}/{tv['unweighted_cells']})",
        f"  shortfall > 0    : all={tv['positive_shortfall_all_cells']}/{tv['total_cells']} (weighted={tv['positive_shortfall_weighted_cells']}/{tv['weighted_cells']}, unweighted={tv['positive_shortfall_unweighted_cells']}/{tv['unweighted_cells']})",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only reproducible audit of the PARSEC Phase 2 archive."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--pred-dir", type=Path, default=None)
    parser.add_argument("--primary-run", type=str, default=PRIMARY_RUN_DEFAULT)
    parser.add_argument("--format", choices=("json", "text"), default="json")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any audit consistency check fails.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_archive_audit(
        repo_root=args.repo_root,
        summary_path=args.summary,
        manifest_path=args.manifest,
        pred_dir=args.pred_dir,
        primary_run_id=args.primary_run,
    )
    if args.format == "text":
        print(format_text_report(report))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    if args.strict and not report["all_checks_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
