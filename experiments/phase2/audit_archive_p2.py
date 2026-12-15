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

    for stream_key in H3B_STREAMS:
        sc = primary_h3b[stream_key]
        mahal_aurc = float(sc["mahalanobis_ood_aurc"])
        variants = sc["variants"]
        global_aurc = float(variants["global_split"]["aurc"])

        per_variant: Dict[str, Any] = {}
        for vname in ALL_H3B_VARIANTS:
            vd = variants[vname]
            aurc_v = float(vd["aurc"])
            rel_mahal = (mahal_aurc - aurc_v) / mahal_aurc
            stored_rel = float(vd["rel_aurc_vs_mahalanobis"])
            if abs(rel_mahal - stored_rel) > rel_tol:
                stored_rel_mismatches.append(f"{primary_run_id}:{stream_key}:{vname}")
            diff_vs_global = aurc_v - global_aurc
            rel_gain_vs_global = (global_aurc - aurc_v) / global_aurc if global_aurc > 0.0 else 0.0
            per_variant[vname] = {
                "aurc": aurc_v,
                "rel_gain_vs_mahalanobis": rel_mahal,
                "stored_rel_aurc_vs_mahalanobis": stored_rel,
                "abs_diff_vs_global": diff_vs_global,
                "rel_gain_vs_global": rel_gain_vs_global,
            }

        four_vals = [per_variant[v]["aurc"] for v in FOUR_TIED_VARIANTS]
        max_four_spread = max(four_vals) - min(four_vals)
        primary_streams[stream_key] = {
            "n_stream": int(sc["n_stream"]),
            "mahalanobis_ood_aurc": mahal_aurc,
            "four_variant_tie": bool(max_four_spread <= tie_tol),
            "four_variant_max_spread": float(max_four_spread),
            "ss_wcp_incremental_gain_vs_global_abs": float(
                global_aurc - per_variant["ss_wcp_full"]["aurc"]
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
            mahal = float(sc["mahalanobis_ood_aurc"])
            g = float(v["global_split"]["aurc"])
            ss = float(v["ss_mcp_h3a"]["aurc"])
            ps = float(v["ps_wcp_h3b"]["aurc"])
            sw = float(v["ss_wcp_full"]["aurc"])

            n_runs += 1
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

    gate_f5_rel = float(summary["gates"]["P2-F5"]["evidence"]["rel_aurc_vs_mahalanobis"])
    primary_100_rel = primary_streams["rate_100pct"]["variants"]["ss_wcp_full"][
        "rel_gain_vs_mahalanobis"
    ]
    gate_f5_match = abs(gate_f5_rel - primary_100_rel) <= rel_tol

    return {
        "primary_run_id": primary_run_id,
        "primary_streams": primary_streams,
        "cross_run_summary": cross_run_by_stream,
        "p2_f5_rel_aurc_matches_recomputed": bool(gate_f5_match),
        "stored_rel_mismatches": stored_rel_mismatches,
        "checks_ok": bool(
            primary_streams["rate_100pct"]["four_variant_tie"]
            and gate_f5_match
            and not stored_rel_mismatches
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
                    vd["abstain_rate"],
                    vd["mean_set_size"],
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
    h4 = summary["h4_velocity"]
    gate = summary["gates"]["P2-F6"]
    holm_gf = summary["holm_bonferroni"]["gate_family"]
    pd = h4["paired_diff_vel_minus_base_para_ece"]

    para_base = float(h4["para_ece_base"])
    para_vel = float(h4["para_ece_vel"])
    recomputed_diff = para_vel - para_base
    recomputed_gain = para_base - para_vel

    diff_point = float(pd["diff_point"])
    ci_lo = float(pd["lo"])
    ci_hi = float(pd["hi"])
    p_greater = float(pd["p_greater"])
    p_less = float(pd["p_less"])
    p_two_sided = float(pd["p_two_sided"])

    gate_p_raw = float(gate["p_raw"])
    gate_p_holm = float(gate["p_holm"])
    holm_reject = bool(holm_gf["reject"]["P2-F6"])

    diff_consistent = (
        abs(recomputed_diff - diff_point) <= tol
        and abs(recomputed_gain - float(h4["abs_k2_ece_gain"])) <= tol
    )
    uses_two_sided_p = abs(gate_p_raw - p_two_sided) <= tol
    direction_is_degradation = bool(diff_point > 0.0 and ci_lo > 0.0 and p_less >= 0.999)
    holm_rejects_in_degradation_direction = bool(holm_reject and direction_is_degradation)
    formal_kill_preserved = bool(
        gate.get("status") == "kill" and gate.get("reason") == "latency_unjustified_kill"
    )

    return {
        "n_calib_vel": int(h4["n_calib_vel"]),
        "n_eval_vel": int(h4["n_eval_vel"]),
        "pilot_auroc": float(h4["pilot_auroc"]),
        "pilot_verdict": h4["pilot_verdict"],
        "esl_fpr_base": float(h4["esl_fpr_base"]),
        "esl_fpr_vel": float(h4["esl_fpr_vel"]),
        "rel_esl_fpr_reduction": float(h4["rel_esl_fpr_reduction"]),
        "para_ece_base": para_base,
        "para_ece_vel": para_vel,
        "diff_vel_minus_base": diff_point,
        "abs_k2_ece_gain": float(h4["abs_k2_ece_gain"]),
        "rel_k2_ece_reduction": float(h4["rel_k2_ece_reduction"]),
        "ci_95_vel_minus_base": [ci_lo, ci_hi],
        "p_greater_vel_worse": p_greater,
        "p_less_vel_better": p_less,
        "p_two_sided": p_two_sided,
        "gate_status": gate["status"],
        "gate_reason": gate["reason"],
        "gate_p_raw": gate_p_raw,
        "gate_p_holm": gate_p_holm,
        "holm_gate_family_reject": holm_reject,
        "diff_consistent": bool(diff_consistent),
        "gate_uses_two_sided_p": bool(uses_two_sided_p),
        "direction_is_degradation": direction_is_degradation,
        "holm_rejects_in_degradation_direction": holm_rejects_in_degradation_direction,
        "formal_kill_preserved": formal_kill_preserved,
        "checks_ok": bool(diff_consistent and uses_two_sided_p and formal_kill_preserved),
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
    h2 = run["h2_survival"]
    h2_calibrators = {
        cname: {
            "clean_id_ece_db": float(cv["clean_id_ece_db"]),
            "ood_traj_ece_db": float(cv["overall_ood_traj"]["ece_db"]),
            "ood_traj_brier": float(cv["overall_ood_traj"]["brier"]),
            "ood_traj_auroc": float(cv["overall_ood_traj"]["auroc"]),
        }
        for cname, cv in sorted(h2["by_calibrator"].items())
    }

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
            "rel_ece_vs_temp": float(h2["rel_ece_vs_temp"]),
            "rel_brier_vs_temp": float(h2["rel_brier_vs_temp"]),
            "rel_ece_vs_static_qats": float(h2["rel_ece_vs_static_qats"]),
            "clean_ece_drift": float(h2["clean_ece_drift"]),
            "by_calibrator": h2_calibrators,
        },
        "preserved_formal_gates": formal_gates,
        "checks_ok": bool(summary_sha_matches_manifest is not False),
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

    # A partial inspection without a verifiable inventory is not a clean archive.
    all_ok = (
        boundaries["summary_sha256_matches_manifest"] is True
        and npz_meta["manifest_inputs_match"] is True
        and npz_meta["n_npz_total"] > 0
        and all(
            sec["checks_ok"]
            for sec in (aurc, set_decomp, h4_dir, k1_fb, npz_meta, boundaries)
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
    }


def format_text_report(report: Dict[str, Any]) -> str:
    """Format a compact human-readable audit summary for terminal inspection."""
    aurc_100 = report["aurc_attribution"]["primary_streams"]["rate_100pct"]
    sd = report["binary_set_decomposition"]
    h4 = report["h4_direction"]
    k1 = report["k1_fallback"]
    nm = report["npz_metadata_only"]
    bd = report["archived_vs_rerun_and_comparators"]

    lines = [
        f"PARSEC Phase 2 Archive Audit ({report['contract']})",
        f"  all_checks_ok : {report['all_checks_ok']}",
        f"  primary_run   : {report['primary_run_id']}",
        f"  summary_sha256: {bd['summary_sha256_actual']} (manifest_match={bd['summary_sha256_matches_manifest']})",
        "",
        "[1] AURC Attribution (100% shift, primary run)",
        f"  mahalanobis_aurc : {aurc_100['mahalanobis_ood_aurc']:.6f}",
        f"  ss_wcp_full_aurc : {aurc_100['variants']['ss_wcp_full']['aurc']:.6f}",
        f"  global_split_aurc: {aurc_100['variants']['global_split']['aurc']:.6f}",
        f"  4-variant tie    : {aurc_100['four_variant_tie']} (max_spread={aurc_100['four_variant_max_spread']:.2e})",
        f"  rel vs mahal     : {aurc_100['variants']['ss_wcp_full']['rel_gain_vs_mahalanobis']:+.6f}",
        f"  inc vs global    : {aurc_100['ss_wcp_incremental_gain_vs_global_rel']:+.6f}",
        "",
        "[2] Binary Conformal Set Decomposition",
        f"  cells valid      : {sd['valid_cells']}/{sd['total_cells']} (invalid={len(sd['invalid_cells'])})",
        f"  primary 4-var p2 : all_empty_abstention={sd['primary_four_variants_all_empty_abstention']}",
        "",
        "[3] H4 Direction & P2-F6",
        f"  para_ece base/vel: {h4['para_ece_base']:.6f} -> {h4['para_ece_vel']:.6f} (diff={h4['diff_vel_minus_base']:+.6f}, 95% CI={h4['ci_95_vel_minus_base']})",
        f"  p_greater/p_less : {h4['p_greater_vel_worse']:.6f} / {h4['p_less_vel_better']:.6f} (p_two_sided={h4['p_two_sided']:.6f})",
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
