"""Unit and round-trip tests for Phase 2 manuscript renderer & strict number verifier."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RENDER_SCRIPT = REPO_ROOT / "experiments" / "phase2" / "render_paper_p2.py"
VERIFY_SCRIPT = REPO_ROOT / "experiments" / "phase2" / "verify_paper_numbers.py"
TEMPLATES_DIR = REPO_ROOT / "docs" / "phase2" / "templates"
README_PATH = REPO_ROOT / "README.md"
PREREG_P2_PATH = REPO_ROOT / "docs" / "phase2" / "PREREGISTRATION_P2.md"
PRIOR_ART_P2_PATH = REPO_ROOT / "docs" / "phase2" / "prior-art-addendum.md"

# Minimal valid 1x1 PNG bytes (zero matplotlib required)
_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


render_mod = _load_module("render_paper_p2_mod", RENDER_SCRIPT)
verify_mod = _load_module("verify_paper_numbers_mod", VERIFY_SCRIPT)


def _build_synthetic_summary(h4_killed: bool = False) -> Dict[str, Any]:
    """Construct a complete synthetic parsec-phase2-w7-v2 summary_p2.json payload."""
    mbert_h1 = {
        "eval_clean_id": {
            "ece_db": 0.0241,
            "auroc": 0.9862,
            "brier": 0.0185,
            "transferred_1pct": {"tpr": 0.9410, "fpr": 0.0095, "risk": 0.0112},
        },
        "eval_clean_ood": {
            "ece_db": 0.0418,
            "auroc": 0.9610,
            "brier": 0.0390,
            "transferred_1pct": {"tpr": 0.8725, "fpr": 0.0102, "risk": 0.0480},
        },
        "eval_dipper_paraphrase": {
            "ece_db": 0.1684,
            "auroc": 0.8420,
            "brier": 0.1412,
            "transferred_1pct": {"tpr": 0.4120, "fpr": 0.0115, "risk": 0.1945},
        },
        "mage_ood": {
            "ece_db": 0.0725,
            "auroc": 0.9124,
            "brier": 0.0882,
            "transferred_1pct": {"tpr": 0.7215, "fpr": 0.0120, "risk": 0.1140},
        },
    }

    kev_h1 = {
        "eval_clean_id": {
            "ece_db": 0.0315,
            "auroc": 0.9540,
            "brier": 0.0294,
            "transferred_1pct": {"tpr": 0.9020, "fpr": 0.0098, "risk": 0.0180},
        },
        "eval_clean_ood": {
            "ece_db": 0.0485,
            "auroc": 0.9390,
            "brier": 0.0462,
            "transferred_1pct": {"tpr": 0.8410, "fpr": 0.0105, "risk": 0.0590},
        },
        "eval_dipper_paraphrase": {
            "ece_db": 0.1812,
            "auroc": 0.8190,
            "brier": 0.1550,
            "transferred_1pct": {"tpr": 0.3780, "fpr": 0.0110, "risk": 0.2110},
        },
        "mage_ood": {
            "ece_db": 0.0810,
            "auroc": 0.8960,
            "brier": 0.0975,
            "transferred_1pct": {"tpr": 0.6880, "fpr": 0.0118, "risk": 0.1290},
        },
    }

    desklib_h1 = {
        "eval_clean_id": {
            "ece_db": 0.0190,
            "auroc": 0.9910,
            "brier": 0.0120,
            "transferred_1pct": {"tpr": 0.9650, "fpr": 0.0080, "risk": 0.0090},
        },
        "eval_clean_ood": {
            "ece_db": 0.0210,
            "auroc": 0.9880,
            "brier": 0.0150,
            "transferred_1pct": {"tpr": 0.9500, "fpr": 0.0090, "risk": 0.0120},
        },
        "eval_dipper_paraphrase": {
            "ece_db": 0.0850,
            "auroc": 0.9100,
            "brier": 0.0720,
            "transferred_1pct": {"tpr": 0.7200, "fpr": 0.0100, "risk": 0.0800},
        },
        "mage_ood": {
            "ece_db": 0.0680,
            "auroc": 0.9180,
            "brier": 0.0810,
            "transferred_1pct": {"tpr": 0.7450, "fpr": 0.0110, "risk": 0.1020},
        },
    }

    unicode_audit = {
        "available": True,
        "by_attack": {
            "homoglyph": {
                "raw": {"ece_db": 0.2410, "transferred_1pct": {"tpr": 0.3120}},
                "nfkc": {"ece_db": 0.0320, "transferred_1pct": {"tpr": 0.9340}},
                "delta_nfkc_minus_raw": {"ece_db": -0.2090, "tpr_1pct": 0.6220},
            },
            "zero_width_space": {
                "raw": {"ece_db": 0.2890, "transferred_1pct": {"tpr": 0.2240}},
                "nfkc": {"ece_db": 0.0275, "transferred_1pct": {"tpr": 0.9410}},
                "delta_nfkc_minus_raw": {"ece_db": -0.2615, "tpr_1pct": 0.7170},
            },
            "combined": {
                "raw": {"ece_db": 0.2650, "transferred_1pct": {"tpr": 0.2680}},
                "nfkc": {"ece_db": 0.0298, "transferred_1pct": {"tpr": 0.9375}},
                "delta_nfkc_minus_raw": {"ece_db": -0.2352, "tpr_1pct": 0.6695},
            },
        },
    }

    h2_survival = {
        "available": True,
        "dose_transfer_spearman_rho": 0.6140,
        "rel_ece_vs_temp": 0.4125,
        "rel_brier_vs_temp": 0.3380,
        "rel_ece_vs_static_qats": 0.1640,
        "clean_ece_drift": 0.0042,
        "monotonic_abstention_k12": True,
        "by_calibrator": {
            "global_tscale": {
                "overall_ood_traj": {
                    "ece_db": 0.1840,
                    "brier": 0.1720,
                    "transferred_1pct": {"risk": 0.2140},
                    "transferred_1pct_cov80": {"risk": 0.1680},
                },
                "by_dose_k": {
                    "k0": {"ece_db": 0.0241},
                    "k1": {"ece_db": 0.1420},
                    "k2": {"ece_db": 0.2110},
                    "k3": {"ece_db": 0.2490},
                    "k4": {"ece_db": 0.2780},
                },
                "clean_id_ece_db": 0.0241,
            },
            "platt": {
                "overall_ood_traj": {
                    "ece_db": 0.1710,
                    "brier": 0.1630,
                    "transferred_1pct": {"risk": 0.2050},
                    "transferred_1pct_cov80": {"risk": 0.1590},
                },
                "by_dose_k": {
                    "k0": {"ece_db": 0.0255},
                    "k1": {"ece_db": 0.1320},
                    "k2": {"ece_db": 0.1980},
                    "k3": {"ece_db": 0.2340},
                    "k4": {"ece_db": 0.2610},
                },
                "clean_id_ece_db": 0.0255,
            },
            "static_qats": {
                "overall_ood_traj": {
                    "ece_db": 0.1293,
                    "brier": 0.1325,
                    "transferred_1pct": {"risk": 0.1780},
                    "transferred_1pct_cov80": {"risk": 0.1290},
                },
                "by_dose_k": {
                    "k0": {"ece_db": 0.0268},
                    "k1": {"ece_db": 0.1040},
                    "k2": {"ece_db": 0.1480},
                    "k3": {"ece_db": 0.1760},
                    "k4": {"ece_db": 0.1940},
                },
                "clean_id_ece_db": 0.0268,
            },
            "dqats": {
                "overall_ood_traj": {
                    "ece_db": 0.1081,
                    "brier": 0.1139,
                    "transferred_1pct": {"risk": 0.1520},
                    "transferred_1pct_cov80": {"risk": 0.1040},
                },
                "by_dose_k": {
                    "k0": {"ece_db": 0.0283},
                    "k1": {"ece_db": 0.0815},
                    "k2": {"ece_db": 0.1190},
                    "k3": {"ece_db": 0.1460},
                    "k4": {"ece_db": 0.1690},
                },
                "clean_id_ece_db": 0.0283,
            },
        },
    }

    h3a = {
        "allowed_ood_eval": True,
        "typo_extra_fn": 0.0210,
        "variants": {
            "global_split": {
                "worst_esl_group": "cefr_A",
                "worst_esl_fpr": 0.0680,
                "esl_disparity": {"max_min_gap": 0.0590, "ref_gap": 0.0560},
                "esl_abstain_rate": 0.0410,
                "neg_ctrl_abstain_rate": 0.0320,
                "neg_ctrl_fpr": 0.0095,
                "clean_ai_tpr": 0.9350,
                "p0_1_guard": {"selected_k": 1},
            },
            "length_mcp_2505_05084": {
                "worst_esl_group": "cefr_A",
                "worst_esl_fpr": 0.0440,
                "esl_disparity": {"max_min_gap": 0.0360, "ref_gap": 0.0340},
                "esl_abstain_rate": 0.0820,
                "neg_ctrl_abstain_rate": 0.0540,
                "neg_ctrl_fpr": 0.0102,
                "clean_ai_tpr": 0.9120,
                "p0_1_guard": {"selected_k": None},
            },
            "ss_mcp_h3a": {
                "worst_esl_group": "cefr_A",
                "worst_esl_fpr": 0.0195,
                "esl_disparity": {"max_min_gap": 0.0140, "ref_gap": 0.0125},
                "esl_abstain_rate": 0.1420,
                "neg_ctrl_abstain_rate": 0.0710,
                "neg_ctrl_fpr": 0.0098,
                "clean_ai_tpr": 0.8960,
                "p0_1_guard": {"selected_k": 4},
            },
            "ps_wcp_h3b": {
                "worst_esl_group": "cefr_B",
                "worst_esl_fpr": 0.0280,
                "esl_disparity": {"max_min_gap": 0.0210, "ref_gap": 0.0190},
                "esl_abstain_rate": 0.1180,
                "neg_ctrl_abstain_rate": 0.0640,
                "neg_ctrl_fpr": 0.0101,
                "clean_ai_tpr": 0.9080,
                "p0_1_guard": {"selected_k": 1},
            },
            "ss_wcp_full": {
                "worst_esl_group": "cefr_A",
                "worst_esl_fpr": 0.0185,
                "esl_disparity": {"max_min_gap": 0.0132, "ref_gap": 0.0118},
                "esl_abstain_rate": 0.1510,
                "neg_ctrl_abstain_rate": 0.0740,
                "neg_ctrl_fpr": 0.0096,
                "clean_ai_tpr": 0.8910,
                "p0_1_guard": {"selected_k": 4},
            },
        },
    }

    def _stream(cov_ss: float, neff: float, aurc_ss: float, mahal: float) -> Dict[str, Any]:
        rel = round((mahal - aurc_ss) / mahal, 6)
        return {
            "mahalanobis_ood_aurc": mahal,
            "mahalanobis_abstain_rate": 0.1800,
            "variants": {
                "global_split": {
                    "coverage": cov_ss - 0.075,
                    "abstain_rate": 0.0600,
                    "mean_set_size": 1.0600,
                    "n_eff_ratio": 1.0000,
                    "tv_bound": 0.2400,
                    "unbounded_frac": 0.0000,
                    "aurc": mahal - 0.002,
                    "rel_aurc_vs_mahalanobis": round(0.002 / mahal, 6),
                },
                "ss_wcp_full": {
                    "coverage": cov_ss,
                    "abstain_rate": 0.1840,
                    "mean_set_size": 1.1840,
                    "n_eff_ratio": neff,
                    "tv_bound": 0.1950,
                    "unbounded_frac": 0.0120,
                    "aurc": aurc_ss,
                    "rel_aurc_vs_mahalanobis": rel,
                },
            },
        }

    h3b = {
        "rate_100pct": _stream(0.9040, 0.3420, 0.0480, 0.0640),
        "rate_30pct": _stream(0.9110, 0.5120, 0.0320, 0.0410),
        "rate_10pct": _stream(0.9080, 0.7240, 0.0210, 0.0260),
    }

    if h4_killed:
        h4_velocity: Dict[str, Any] = {
            "available": False,
            "reason": "early-kill Burst 1 triggered (pilot AUROC < 0.60)",
            "pilot_auroc": 0.5420,
            "pilot_verdict": "kill",
        }
        p2_f6_gate: Dict[str, Any] = {
            "hypothesis": "H4 (Manifold Contraction Physics Booster)",
            "status": "kill",
            "reason": "early_kill_pilot_auroc_below_0.60",
            "p_raw": None,
            "p_holm": None,
            "evidence": {"pilot_auroc": 0.5420},
        }
    else:
        h4_velocity = {
            "available": True,
            "n_calib_vel": 2000,
            "n_eval_vel": 6000,
            "pilot_auroc": 0.7180,
            "esl_fpr_base": 0.0420,
            "esl_fpr_vel": 0.0240,
            "rel_esl_fpr_reduction": 0.4286,
            "para_ece_base": 0.1480,
            "para_ece_vel": 0.1040,
            "rel_k2_ece_reduction": 0.2973,
            "abs_k2_ece_gain": 0.0440,
        }
        p2_f6_gate = {
            "hypothesis": "H4 (Manifold Contraction Physics Booster)",
            "status": "pass",
            "reason": "h4_passes_pilot_and_full_criteria",
            "p_raw": 0.0040,
            "p_holm": 0.0080,
            "evidence": {
                "pilot_auroc": 0.7180,
                "rel_esl_fpr_reduction": 0.4286,
                "rel_k2_ece_reduction": 0.2973,
                "abs_k2_ece_gain": 0.0440,
            },
        }

    return {
        "schema_version": 2,
        "contract": "parsec-phase2-w7-v2",
        "config": {
            "n_resamples": 2000,
            "bootstrap_seed": 0,
            "alpha_fwer": 0.05,
            "style_k_candidates": [4, 6],
            "min_stratum_size": 250,
            "min_human_stratum_size": 250,
        },
        "contamination_guard": {
            "barred_runs": ["ext_desklib"],
            "raid_ood_headline_runs": ["kev_fitted_clean_fit_s42", "mbert_large_clean_fit_s42"],
            "allowed_ood_evals_for_barred": ["unseen_paraphrasers", "esl", "mage"],
        },
        "runs": {
            "mbert_large_clean_fit_s42": {
                "run_id": "mbert_large_clean_fit_s42",
                "meta": {"regime": "clean_fit", "seed": 42},
                "barred_from_raid_ood_claims": False,
                "h1_strata": mbert_h1,
                "unicode_norm_audit": unicode_audit,
                "h2_survival": h2_survival,
                "h3_conformal": {"h3a_esl_fairness": h3a, "h3b_shift_coverage": h3b},
            },
            "kev_fitted_clean_fit_s42": {
                "run_id": "kev_fitted_clean_fit_s42",
                "meta": {"regime": "clean_fit", "seed": 42},
                "barred_from_raid_ood_claims": False,
                "h1_strata": kev_h1,
                "unicode_norm_audit": {"available": False, "by_attack": {}},
                "h2_survival": {"available": False},
                "h3_conformal": {},
            },
            "ext_desklib": {
                "run_id": "ext_desklib",
                "meta": {"regime": "external", "seed": 0},
                "barred_from_raid_ood_claims": True,
                "h1_strata": desklib_h1,
                "unicode_norm_audit": {"available": False, "by_attack": {}},
                "h2_survival": {"available": False},
                "h3_conformal": {},
            },
        },
        "h4_velocity": h4_velocity,
        "gates": {
            "P2-F1": {
                "hypothesis": "H1a (Scale Replication)",
                "status": "pass",
                "reason": "clean_calibrated_and_paraphrase_degradation_confirmed",
                "p_raw": 0.0005,
                "p_holm": 0.0025,
                "evidence": {
                    "clean_best_ece_db": 0.0241,
                    "mbert_para_ece_db": 0.1684,
                    "mbert_para_risk_1pct": 0.1945,
                    "mbert_clean_risk_1pct": 0.0112,
                },
            },
            "P2-F2": {
                "hypothesis": "H1b (Authentic PointerHead kev_fitted)",
                "status": "pass",
                "reason": "kev_fitted_passes_all_criteria",
                "p_raw": None,
                "p_holm": None,
                "ood_tpr_gap": 0.0315,
                "evidence": {
                    "kev_clean_auroc": 0.9540,
                    "kev_clean_ece_db": 0.0315,
                    "kev_ood_tpr_1pct": 0.8410,
                    "mbert_ood_tpr_1pct": 0.8725,
                },
            },
            "P2-F3": {
                "hypothesis": "H2 (D-QATS)",
                "status": "pass",
                "reason": "dqats_passes_all_criteria",
                "p_raw": 0.0010,
                "p_holm": 0.0040,
                "evidence": {
                    "rel_ece_vs_temp": 0.4125,
                    "rel_brier_vs_temp": 0.3380,
                    "rel_ece_vs_static_qats": 0.1640,
                    "clean_ece_drift": 0.0042,
                    "dose_spearman_rho": 0.6140,
                    "monotonic_abstention_k12": True,
                },
            },
            "P2-F4": {
                "hypothesis": "H3a (SS-MCP ESL Fairness + Negative Control)",
                "status": "pass",
                "reason": "ss_mcp_passes_fairness_and_negative_control",
                "p_raw": 0.0020,
                "p_holm": 0.0060,
                "evidence": {
                    "rel_gap_reduction": 0.7768,
                    "beats_length_mcp": True,
                    "worst_esl_fpr": 0.0195,
                    "clean_ai_tpr_loss": 0.0390,
                    "neg_ctrl_abstention": 0.0710,
                    "neg_ctrl_fpr": 0.0098,
                    "typo_extra_fn": 0.0210,
                },
            },
            "P2-F5": {
                "hypothesis": "H3b (PS-WCP / Composed SS-WCP Shift Coverage)",
                "status": "pass",
                "reason": "ps_wcp_passes_shift_coverage_and_aurc",
                "p_raw": 0.0030,
                "p_holm": 0.0060,
                "evidence": {
                    "cov_pure_100": 0.9040,
                    "cov_mixed_30": 0.9110,
                    "cov_mixed_10": 0.9080,
                    "min_n_eff_ratio": 0.3420,
                    "rel_aurc_vs_mahalanobis": 0.2500,
                },
            },
            "P2-F6": p2_f6_gate,
            "P2-F7": {
                "hypothesis": "Engineering & Phase 1 Preservation Gate",
                "status": "pass",
                "reason": "all_engineering_checks_passed",
                "p_raw": None,
                "p_holm": None,
                "evidence": {
                    "phase1_frozen_clean": True,
                    "pytest_passed": True,
                    "pure_numpy_core": True,
                    "storage_hygiene_ok": True,
                },
            },
        },
        "holm_bonferroni": {
            "alpha_fwer": 0.05,
            "all_confirmatory": {
                "alpha": 0.05,
                "tests": {
                    "mbert_large_clean_fit_s42:dipper_vs_clean_ece": {
                        "raw_p": 0.0005,
                        "adjusted_p": 0.0020,
                        "reject": True,
                    },
                    "mbert_large_clean_fit_s42:dqats_vs_tscale_ece": {
                        "raw_p": 0.0010,
                        "adjusted_p": 0.0030,
                        "reject": True,
                    },
                    "mbert_large_clean_fit_s42:ss_mcp_vs_global_esl_fpr": {
                        "raw_p": 0.0020,
                        "adjusted_p": 0.0040,
                        "reject": True,
                    },
                    "mbert_large_clean_fit_s42:ss_wcp_vs_mahal_aurc_100pct": {
                        "raw_p": 0.0030,
                        "adjusted_p": 0.0040,
                        "reject": True,
                    },
                },
            },
        },
    }


def _setup_workspace(tmp_path: Path, h4_killed: bool = False, short_fig_names: bool = False) -> Dict[str, Path]:
    """Create a realistic minimal repo tree in tmp_path so every relative link resolves on disk."""
    # Mirror referenced doc/config stubs so link verification exercises real disk existence
    for rel in (
        "PREREGISTRATION.md",
        "configs/phase2/phase2_spec.yaml",
        "docs/RESULTS.md",
        "docs/prior-art.md",
        "docs/phase2/PREREGISTRATION_P2.md",
        "docs/phase2/ARCHIVE_AUDIT.md",
        "docs/phase2/prior-art-addendum.md",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# Stub for {rel}\n", encoding="utf-8")

    summary_path = tmp_path / "results" / "phase2" / "summary_p2.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(_build_synthetic_summary(h4_killed=h4_killed), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    fig_dir = tmp_path / "results" / "phase2" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_names = (
        ["fig1.png", "fig2.png", "fig3.png", "fig4.png"]
        if short_fig_names
        else [
            "fig1_esl_fpr_disparity.png",
            "fig2_recursive_survival.png",
            "fig3_defense_pareto.png",
            "fig4_kev_and_h4_diagnostics.png",
        ]
    )
    for fn in fig_names:
        (fig_dir / fn).write_bytes(_MINIMAL_PNG)

    return {
        "summary": summary_path,
        "out_dir": tmp_path / "docs" / "phase2",
        "fig_dir": fig_dir,
    }


def test_round_trip_render_byte_deterministic_and_strict_verify_pass(tmp_path: Path, capsys):
    ws = _setup_workspace(tmp_path, h4_killed=False, short_fig_names=False)

    rc1 = render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
    ])
    assert rc1 == 0
    results_md = ws["out_dir"] / "RESULTS_P2.md"
    paper_md = ws["out_dir"] / "paper_v2.md"
    assert results_md.is_file()
    assert paper_md.is_file()

    snap_results = results_md.read_bytes()
    snap_paper = paper_md.read_bytes()

    # Re-render must be byte-identical (wall-clock-free deterministic output)
    rc2 = render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ])
    assert rc2 == 0
    assert results_md.read_bytes() == snap_results
    assert paper_md.read_bytes() == snap_paper

    # Strict verifier must exit 0 on rendered Phase 2 docs AND real repo README.md
    capsys.readouterr()
    rc_ver = verify_mod.main([
        "--summary", str(ws["summary"]),
        "--docs", str(results_md), str(paper_md), str(README_PATH),
        "--json",
    ])
    out = json.loads(capsys.readouterr().out)
    assert rc_ver == 0, f"expected verifier pass, got errors: {out['errors']}"
    assert out["ok"] is True
    assert out["error_count"] == 0
    assert out["docs_checked"] == 3


def test_round_trip_early_killed_h4_and_short_figure_names(tmp_path: Path):
    ws = _setup_workspace(tmp_path, h4_killed=True, short_fig_names=True)
    rc = render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ])
    assert rc == 0

    results_md = ws["out_dir"] / "RESULTS_P2.md"
    paper_md = ws["out_dir"] / "paper_v2.md"
    assert "../../results/phase2/figures/fig1.png" in paper_md.read_text(encoding="utf-8")

    report = verify_mod.verify_documents(ws["summary"], [results_md, paper_md])
    assert report["ok"] is True, report["errors"]


def test_verifier_catches_number_tampering_gate_flip_and_barred_violation(tmp_path: Path):
    ws = _setup_workspace(tmp_path)
    assert render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ]) == 0
    results_md = ws["out_dir"] / "RESULTS_P2.md"
    paper_md = ws["out_dir"] / "paper_v2.md"
    orig_results = results_md.read_text(encoding="utf-8")
    orig_paper = paper_md.read_text(encoding="utf-8")

    # 1. Tamper table numeric cell (Clean ID ECE_db 0.0241 -> 0.0999)
    results_md.write_text(orig_results.replace("| 0.0241", "| 0.0999", 1), encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [results_md])
    assert not rep["ok"]
    assert any("value mismatch" in e for e in rep["errors"])

    # 2. Flip gate status in table (P2-F3 pass -> kill)
    flipped_gate = re.sub(r"(\|\s*P2-F3\s*\|[^|]+\|\s*)pass", r"\1kill", orig_results, count=1)
    assert flipped_gate != orig_results
    results_md.write_text(flipped_gate, encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [results_md])
    assert not rep["ok"]
    assert any("P2-F3 status mismatch" in e for e in rep["errors"])

    # 3. Replace BARRED with numeric value for RAID-trained ext_desklib
    results_md.write_text(orig_results.replace("BARRED", "0.0210", 1), encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [results_md])
    assert not rep["ok"]
    assert any("must show 'BARRED'" in e for e in rep["errors"])

    # 4. Tamper inline prose headline in paper_v2.md
    paper_md.write_text(orig_paper.replace("clean ID debiased ECE is `0.0241`", "clean ID debiased ECE is `0.5555`"), encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [paper_md])
    assert not rep["ok"]
    assert any("inline primary.h1.clean_id_ece" in e for e in rep["errors"])


def test_verifier_catches_placeholders_pii_gfm_math_and_missing_figure(tmp_path: Path):
    ws = _setup_workspace(tmp_path)
    assert render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ]) == 0
    paper_md = ws["out_dir"] / "paper_v2.md"
    base_text = paper_md.read_text(encoding="utf-8")

    # A. Unresolved placeholder + TODO
    bad_ph = tmp_path / "docs" / "phase2" / "bad_ph.md"
    bad_ph.write_text("# Draft\nValue: {{UNREPLACED_TOKEN}} and TODO fill later.\n", encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [bad_ph])
    assert not rep["ok"]
    assert any("unresolved template token" in e for e in rep["errors"])
    assert any("unresolved placeholder word" in e for e in rep["errors"])

    # B. Private email, local user path & token leak
    bad_pii = tmp_path / "docs" / "phase2" / "bad_pii.md"
    bad_pii.write_text(
        "# Notes\nContact alice@example.org at /Users/secretuser/work with token hf_abcdefghijklmnopqrstuvwxyz1234.\n",
        encoding="utf-8",
    )
    rep = verify_mod.verify_documents(ws["summary"], [bad_pii])
    assert not rep["ok"]
    assert any("email_address" in e for e in rep["errors"])
    assert any("local_macos_user_path" in e for e in rep["errors"])
    assert any("huggingface_token" in e for e in rep["errors"])

    # C. Broken GFM table (unescaped | inside cell) & corrupted math
    bad_gfm = tmp_path / "docs" / "phase2" / "bad_gfm.md"
    bad_gfm.write_text(
        "| ColA | ColB |\n"
        "| --- | --- |\n"
        "| `|C(x)| != 1` | ok |\n\n"
        "Broken inline $ x + 1$ and unclosed display:\n\n"
        "$$\n"
        "y = mx + b\n",
        encoding="utf-8",
    )
    rep = verify_mod.verify_documents(ws["summary"], [bad_gfm])
    assert not rep["ok"]
    assert any("unescaped '|'" in e for e in rep["errors"])
    assert any("broken GFM inline math spacing" in e for e in rep["errors"])
    assert any("unclosed '$$' display math block" in e for e in rep["errors"])

    # D. Missing figure on disk
    (ws["fig_dir"] / "fig4_kev_and_h4_diagnostics.png").unlink()
    paper_md.write_text(base_text, encoding="utf-8")
    rc = verify_mod.main(["--summary", str(ws["summary"]), "--docs", str(paper_md)])
    assert rc == 1


def test_cli_missing_inputs_exit_code_2(tmp_path: Path):
    missing = tmp_path / "nope.json"
    assert render_mod.main(["--summary", str(missing), "--out-dir", str(tmp_path / "out")]) == 2
    assert verify_mod.main(["--summary", str(missing), "--docs", str(README_PATH)]) == 2


# ---------------------------------------------------------------------------
# Full 19-Run Stress Test (3-seed aggregation, desklib BARRED, eval_unicode_norm,
# PILOT_PASS & PILOT_KILL) + Mocked --gh-markdown HTML Audit + Privacy Self-Audit
# ---------------------------------------------------------------------------

_FULL_19_RUN_SPECS: Tuple[Tuple[str, str, str, int, bool, float], ...] = (
    # ModernBERT-large: clean_fit x3 + para_aug x3 (6 runs)
    ("mbert_large_clean_fit_s42", "mbert_large", "clean_fit", 42, False, 0.0000),
    ("mbert_large_clean_fit_s1337", "mbert_large", "clean_fit", 1337, False, 0.0018),
    ("mbert_large_clean_fit_s2026", "mbert_large", "clean_fit", 2026, False, -0.0011),
    ("mbert_large_para_aug_s42", "mbert_large", "para_aug", 42, False, -0.0035),
    ("mbert_large_para_aug_s1337", "mbert_large", "para_aug", 1337, False, -0.0022),
    ("mbert_large_para_aug_s2026", "mbert_large", "para_aug", 2026, False, -0.0041),
    # DeBERTa-v3-large: clean_fit x3 + para_aug x1 (4 runs)
    ("deberta_large_clean_fit_s42", "deberta_large", "clean_fit", 42, False, 0.0045),
    ("deberta_large_clean_fit_s1337", "deberta_large", "clean_fit", 1337, False, 0.0061),
    ("deberta_large_clean_fit_s2026", "deberta_large", "clean_fit", 2026, False, 0.0038),
    ("deberta_large_para_aug_s42", "deberta_large", "para_aug", 42, False, 0.0020),
    # Authentic LoRA PointerHead kev_fitted: clean_fit x3 + para_aug x3 (6 runs)
    ("kev_fitted_clean_fit_s42", "kev_fitted", "clean_fit", 42, False, 0.0074),
    ("kev_fitted_clean_fit_s1337", "kev_fitted", "clean_fit", 1337, False, 0.0089),
    ("kev_fitted_clean_fit_s2026", "kev_fitted", "clean_fit", 2026, False, 0.0065),
    ("kev_fitted_para_aug_s42", "kev_fitted", "para_aug", 42, False, 0.0052),
    ("kev_fitted_para_aug_s1337", "kev_fitted", "para_aug", 1337, False, 0.0068),
    ("kev_fitted_para_aug_s2026", "kev_fitted", "para_aug", 2026, False, 0.0047),
    # Zero-shot & external references (3 runs; ext_desklib BARRED from RAID OOD)
    ("zs_surprisal", "zs_surprisal", "zero_shot", 0, False, 0.0420),
    ("ext_radar", "ext_radar", "external", 0, False, 0.0310),
    ("ext_desklib", "ext_desklib", "external", 0, True, -0.0051),
)


def _scale_run_payload(base_run: Dict[str, Any], rid: str, model_key: str, regime: str, seed: int, barred: bool, delta: float) -> Dict[str, Any]:
    run = json.loads(json.dumps(base_run))
    run["run_id"] = rid
    run["meta"] = {"model_key": model_key, "regime": regime, "seed": seed}
    run["barred_from_raid_ood_claims"] = barred

    # Perturb metrics smoothly and deterministically across seeds/models
    for sname, sdata in run["h1_strata"].items():
        sdata["ece_db"] = round(max(0.005, sdata["ece_db"] + delta), 4)
        sdata["brier"] = round(max(0.005, sdata["brier"] + delta * 0.8), 4)
        sdata["auroc"] = round(min(0.995, max(0.65, sdata["auroc"] - delta * 0.5)), 4)
        t1 = sdata["transferred_1pct"]
        t1["tpr"] = round(min(0.99, max(0.15, t1["tpr"] - delta * 1.1)), 4)
        t1["risk"] = round(min(0.45, max(0.002, t1["risk"] + delta * 0.9)), 4)

    # Keep eval_unicode_norm populated on primary/representative backbones (all 3 clean mbert seeds + deberta + kev + ext_radar)
    if rid in {
        "mbert_large_clean_fit_s42",
        "mbert_large_clean_fit_s1337",
        "mbert_large_clean_fit_s2026",
        "deberta_large_clean_fit_s42",
        "kev_fitted_clean_fit_s42",
        "ext_radar",
    }:
        for att, rec in run["unicode_norm_audit"]["by_attack"].items():
            rec["raw"]["ece_db"] = round(max(0.05, rec["raw"]["ece_db"] + delta * 0.5), 4)
            rec["nfkc"]["ece_db"] = round(max(0.01, rec["nfkc"]["ece_db"] + delta * 0.2), 4)
            rec["delta_nfkc_minus_raw"]["ece_db"] = round(rec["nfkc"]["ece_db"] - rec["raw"]["ece_db"], 4)
            rec["raw"]["transferred_1pct"]["tpr"] = round(min(0.95, max(0.05, rec["raw"]["transferred_1pct"]["tpr"] - delta * 0.6)), 4)
            rec["nfkc"]["transferred_1pct"]["tpr"] = round(min(0.98, max(0.50, rec["nfkc"]["transferred_1pct"]["tpr"] - delta * 0.3)), 4)
            rec["delta_nfkc_minus_raw"]["tpr_1pct"] = round(
                rec["nfkc"]["transferred_1pct"]["tpr"] - rec["raw"]["transferred_1pct"]["tpr"], 4
            )
    else:
        run["unicode_norm_audit"] = {"available": False, "by_attack": {}}

    # Perturb H2, H3a, H3b across all 19 runs (even ext_desklib is allowed on unseen paraphrasers & ESL!)
    if run.get("h2_survival", {}).get("available"):
        run["h2_survival"]["dose_transfer_spearman_rho"] = round(
            min(0.95, max(0.32, run["h2_survival"]["dose_transfer_spearman_rho"] - delta * 0.4)), 4
        )
        for cname, cdata in run["h2_survival"]["by_calibrator"].items():
            cdata["overall_ood_traj"]["ece_db"] = round(max(0.02, cdata["overall_ood_traj"]["ece_db"] + delta * 0.7), 4)
            cdata["overall_ood_traj"]["brier"] = round(max(0.02, cdata["overall_ood_traj"]["brier"] + delta * 0.6), 4)
            cdata["clean_id_ece_db"] = round(max(0.005, cdata["clean_id_ece_db"] + delta * 0.5), 4)
            for dk, dv in cdata["by_dose_k"].items():
                dv["ece_db"] = round(max(0.005, dv["ece_db"] + delta * 0.7), 4)

    for vname, vdata in run["h3_conformal"]["h3a_esl_fairness"]["variants"].items():
        vdata["worst_esl_fpr"] = round(min(0.25, max(0.005, vdata["worst_esl_fpr"] + delta * 0.25)), 4)
        vdata["neg_ctrl_abstain_rate"] = round(min(0.11, max(0.01, vdata["neg_ctrl_abstain_rate"] + delta * 0.15)), 4)

    for skey, sdata in run["h3_conformal"]["h3b_shift_coverage"].items():
        for vname, vdata in sdata["variants"].items():
            vdata["coverage"] = round(min(0.945, max(0.82, vdata["coverage"] - delta * 0.12)), 4)

    return run


def _build_full_19_run_summary(h4_killed: bool = False) -> Dict[str, Any]:
    """Build a realistic full 19-run synthetic summary_p2.json with 3-seed aggregates."""
    base = _build_synthetic_summary(h4_killed=h4_killed)
    template_run = base["runs"]["mbert_large_clean_fit_s42"]

    runs: Dict[str, Any] = {}
    for rid, mk, reg, seed, barred, delta in _FULL_19_RUN_SPECS:
        if rid == "kev_fitted_clean_fit_s42":
            r = _scale_run_payload(template_run, rid, mk, reg, seed, barred, delta)
            r["h1_strata"] = json.loads(json.dumps(base["runs"]["kev_fitted_clean_fit_s42"]["h1_strata"]))
            runs[rid] = r
        else:
            runs[rid] = _scale_run_payload(template_run, rid, mk, reg, seed, barred, delta)

    assert len(runs) == 19

    base["runs"] = runs
    barred_runs = sorted(rid for rid, r in runs.items() if r["barred_from_raid_ood_claims"])
    raid_ood_runs = sorted(rid for rid, r in runs.items() if not r["barred_from_raid_ood_claims"])
    base["contamination_guard"] = {
        "barred_runs": barred_runs,
        "raid_ood_headline_runs": raid_ood_runs,
        "allowed_ood_evals_for_barred": ["unseen_paraphrasers", "esl", "mage"],
    }

    # Explicit w7_run_analysis-compatible seed_aggregates (9 groups across 19 runs)
    base["seed_aggregates"] = render_mod.compute_seed_aggregates({"runs": runs})

    # Normalize explicit PILOT_PASS / PILOT_KILL verdict strings matching w6 & report_p2
    if h4_killed:
        base["h4_velocity"]["pilot_verdict"] = "PILOT_KILL"
        base["gates"]["P2-F6"]["pilot_verdict"] = "PILOT_KILL"
    else:
        base["h4_velocity"]["pilot_verdict"] = "PILOT_PASS"
        base["gates"]["P2-F6"]["pilot_verdict"] = "PILOT_PASS"

    return base


def _setup_19_run_workspace(tmp_path: Path, h4_killed: bool = False) -> Dict[str, Path]:
    ws = _setup_workspace(tmp_path, h4_killed=h4_killed, short_fig_names=False)
    summary = _build_full_19_run_summary(h4_killed=h4_killed)
    ws["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ws


@pytest.mark.parametrize("h4_killed,expected_verdict", [(False, "PILOT_PASS"), (True, "PILOT_KILL")])
def test_full_19_run_render_3seed_aggregation_and_strict_verify(
    tmp_path: Path, h4_killed: bool, expected_verdict: str
):
    ws = _setup_19_run_workspace(tmp_path, h4_killed=h4_killed)
    rc = render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ])
    assert rc == 0

    results_md = ws["out_dir"] / "RESULTS_P2.md"
    paper_md = ws["out_dir"] / "paper_v2.md"
    res_txt = results_md.read_text(encoding="utf-8")
    pap_txt = paper_md.read_text(encoding="utf-8")

    # Byte-determinism on full 19-run payload
    snap_res, snap_pap = results_md.read_bytes(), paper_md.read_bytes()
    assert render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ]) == 0
    assert results_md.read_bytes() == snap_res
    assert paper_md.read_bytes() == snap_pap

    # Verify all 19 run IDs, 19/18 counts, 3-seed aggregation groups, desklib BARRED, eval_unicode_norm & H4 verdict
    assert "`19` / `18`" in res_txt
    assert "`runs=19`, `raid_ood_eligible=18`" in pap_txt
    for rid, _, _, _, _, _ in _FULL_19_RUN_SPECS:
        assert f"`{rid}`" in res_txt
        assert f"`{rid}`" in pap_txt
    for grp in (
        "mbert_large_clean_fit",
        "mbert_large_para_aug",
        "deberta_large_clean_fit",
        "deberta_large_para_aug",
        "kev_fitted_clean_fit",
        "kev_fitted_para_aug",
        "zs_surprisal",
        "ext_radar",
        "ext_desklib",
    ):
        assert f"`{grp}`" in res_txt
        assert f"`{grp}`" in pap_txt
    assert "3 (42,1337,2026)" in res_txt
    assert "±" in res_txt
    assert "BARRED" in res_txt
    assert "zero_width_space" in res_txt and "homoglyph" in res_txt
    assert f"`pilot_verdict={expected_verdict}`" in res_txt
    assert f"`pilot_verdict={expected_verdict}`" in pap_txt
    assert expected_verdict in res_txt

    # Strict offline verification across rendered docs + real repo docs (must NEVER invoke subprocess)
    with patch.object(verify_mod.subprocess, "run") as mock_sub:
        rep = verify_mod.verify_documents(
            ws["summary"],
            [results_md, paper_md, README_PATH, PREREG_P2_PATH, PRIOR_ART_P2_PATH],
        )
        assert mock_sub.call_count == 0, "default offline verification must never invoke subprocess/network"
    assert rep["ok"] is True, rep["errors"]
    assert rep["gh_markdown"] is False
    assert rep["docs_checked"] == 5


def test_verifier_catches_3seed_tampering_and_pilot_verdict_flip(tmp_path: Path):
    ws = _setup_19_run_workspace(tmp_path, h4_killed=True)
    assert render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ]) == 0
    results_md = ws["out_dir"] / "RESULTS_P2.md"
    orig = results_md.read_text(encoding="utf-8")

    # 1. Tamper std in 3-seed aggregate row for mbert_large_clean_fit
    tampered_std = re.sub(
        r"(\|\s*`mbert_large_clean_fit`\s*\|[^|\n]+\|[^|\n]+\|\s*[0-9.]+\s*±\s*)[0-9.]+",
        r"\g<1>0.9999",
        orig,
        count=1,
    )
    assert tampered_std != orig
    results_md.write_text(tampered_std, encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [results_md])
    assert not rep["ok"]
    assert any("mbert_large_clean_fit" in e and ".std:" in e for e in rep["errors"])

    # 2. Replace BARRED on ext_desklib in multi-seed table
    tampered_barred = re.sub(
        r"(\|\s*`ext_desklib`\s*\|[^|\n]+\|\s*YES \(RAID-trained\)\s*\|[^|\n]+\|\s*)BARRED",
        r"\g<1>0.0123 ± 0.0000",
        orig,
        count=1,
    )
    assert tampered_barred != orig
    results_md.write_text(tampered_barred, encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [results_md])
    assert not rep["ok"]
    assert any("barred group 'ext_desklib' must show 'BARRED'" in e for e in rep["errors"])

    # 3. Flip PILOT_KILL -> PILOT_PASS in H4 table & prose
    results_md.write_text(orig.replace("PILOT_KILL", "PILOT_PASS"), encoding="utf-8")
    rep = verify_mod.verify_documents(ws["summary"], [results_md])
    assert not rep["ok"]
    assert any("h4.pilot_verdict mismatch" in e for e in rep["errors"])


def test_diagnostic_and_single_pass_columns_are_checked(tmp_path: Path):
    ws = _setup_19_run_workspace(tmp_path, h4_killed=False)
    assert render_mod.main([
        "--summary", str(ws["summary"]), "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR), "--quiet",
    ]) == 0
    path = ws["out_dir"] / "RESULTS_P2.md"
    text = path.read_text(encoding="utf-8")
    assert verify_mod.verify_documents(ws["summary"], [path])["ok"]
    for label, field, table in (
        ("Weight TV Diag", ".tv_bound", "H3b"),
        ("Rel 1-Pass RAID ECE Cut", "h4.rel_k2", "H4"),
        ("Abs 1-Pass RAID ECE Gain", "h4.abs_k2", "H4"),
    ):
        lines = text.splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith("|") and label in line)
        col = [v.strip() for v in lines[header].split("|")].index(label)
        cells = lines[header + 2].split("|")
        cells[col] = " 9.9999 "
        lines[header + 2] = "|".join(cells)
        path.write_text("\n".join(lines), encoding="utf-8")
        report = verify_mod.verify_documents(ws["summary"], [path])
        assert not report["ok"] and any(field in e for e in report["errors"])
        path.write_text(text.replace(label, "Stale label"), encoding="utf-8")
        report = verify_mod.verify_documents(ws["summary"], [path])
        assert not report["ok"] and any(f"missing {table} columns" in e for e in report["errors"])


def test_gh_markdown_flag_mocked_pass_and_html_defect_detection(tmp_path: Path, capsys):
    ws = _setup_19_run_workspace(tmp_path, h4_killed=False)
    assert render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ]) == 0
    paper_md = ws["out_dir"] / "paper_v2.md"
    tables, _ = verify_mod.parse_and_validate_gfm_tables(paper_md, paper_md.read_text(encoding="utf-8"))

    # Valid GitHub-like HTML matching table count + valid math-renderer + valid img/a
    valid_tables_html = "\n".join(
        "<markdown-accessiblity-table><table><thead><tr><th>A</th><th>B</th></tr></thead>"
        "<tbody><tr><td>1</td><td>2</td></tr></tbody></table></markdown-accessiblity-table>"
        for _ in range(len(tables))
    )
    clean_html = (
        valid_tables_html
        + '\n<p>Inline <math-renderer class="js-inline-math">$x_1 + x_2$</math-renderer> and '
        + '<a href="PREREGISTRATION_P2.md">protocol</a>.</p>\n'
        + '<p><math-renderer class="js-display-math">$$\ny = x^2\n$$</math-renderer></p>\n'
        + '<p><img src="../../results/phase2/figures/fig1_esl_fpr_disparity.png" alt="Fig 1"></p>\n'
    )

    calls: List[Tuple[Any, Any]] = []

    def _fake_run_pass(cmd, input=None, **kwargs):
        calls.append((cmd, json.loads(input)))
        return subprocess.CompletedProcess(cmd, 0, stdout=clean_html, stderr="")

    with patch.object(verify_mod.subprocess, "run", side_effect=_fake_run_pass):
        capsys.readouterr()
        rc = verify_mod.main([
            "--summary", str(ws["summary"]),
            "--docs", str(paper_md),
            "--gh-markdown",
            "--json",
        ])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0, out["errors"]
    assert out["gh_markdown"] is True
    assert out["per_doc"][str(paper_md)]["gh_markdown"]["ok"] is True
    assert out["per_doc"][str(paper_md)]["gh_markdown"]["tables_rendered"] == len(tables)
    assert len(calls) == 1
    assert calls[0][0] == ["gh", "api", "/markdown", "-F", "mode=gfm", "--input", "-"]
    assert calls[0][1]["mode"] == "gfm"
    assert "PARSEC-v2" in calls[0][1]["text"]

    # Direct HTML defect tests (every failure mode caught cleanly)
    dummy = tmp_path / "doc.md"
    cases = [
        (
            "leaked_pipe_table",
            "<p>| A | B |<br>\n| --- | --- |<br>\n| 1 | 2 |</p>",
            "unrendered pipe-table",
        ),
        (
            "unescaped_pipe_stray_backtick",
            "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>`</td><td>C(x)</td></tr></tbody></table>",
            "stray backtick",
        ),
        (
            "unrendered_display_math",
            "<p>Intro</p><p>$$<br>\ny = x^2</p>",
            "unrendered '$$'",
        ),
        (
            "corrupted_triple_dollar_math",
            '<p><math-renderer class="js-display-math">$$$\ny = x^2\n$$</math-renderer></p>',
            "corrupted '$$$'",
        ),
        (
            "em_corrupted_inline_math",
            "<p>Ratio $\\hat{w}(x) = \\hat{p}<em>{\\text{target}}(x) / \\hat{p}</em>{\\text{calib}}(x)$</p>",
            "corrupted inline math",
        ),
        (
            "unrendered_md_link_and_img",
            "<p>See [bad link](a b.md) and ![bad img](c d.png).</p>",
            "unrendered Markdown link/image",
        ),
        (
            "missing_img_src",
            '<p><img src="" alt="empty"></p>',
            "missing src",
        ),
    ]
    for label, bad_html, expected_substr in cases:
        res = verify_mod.inspect_gh_markdown_html(dummy, bad_html)
        assert res["ok"] is False, f"expected failure for {label}"
        assert any(expected_substr in e for e in res["errors"]), (
            f"{label}: expected {expected_substr!r} in {res['errors']}"
        )

    # Subprocess error handling: non-zero exit, missing gh CLI, timeout
    with patch.object(
        verify_mod.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["gh"], 1, stdout="", stderr="HTTP 401 Unauthorized"),
    ):
        res_fail = verify_mod.check_gh_markdown(dummy, "# hi\n")
        assert res_fail["ok"] is False
        assert any("rc=1" in e and "401" in e for e in res_fail["errors"])

    with patch.object(verify_mod.subprocess, "run", side_effect=FileNotFoundError("gh")):
        res_missing = verify_mod.check_gh_markdown(dummy, "# hi\n")
        assert res_missing["ok"] is False
        assert any("not found" in e for e in res_missing["errors"])

    with patch.object(
        verify_mod.subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired(["gh"], 30),
    ):
        res_to = verify_mod.check_gh_markdown(dummy, "# hi\n", timeout=30.0)
        assert res_to["ok"] is False
        assert any("timed out" in e for e in res_to["errors"])


def test_repo_docs_and_scripts_zero_pii_local_paths_or_telemetry():
    """Owned Phase 2 docs, templates, README, renderer, and verifier must stay 100% PII/telemetry-free."""
    targets = [
        README_PATH,
        PREREG_P2_PATH,
        PRIOR_ART_P2_PATH,
        TEMPLATES_DIR / "RESULTS_P2.tmpl.md",
        TEMPLATES_DIR / "paper_v2.tmpl.md",
        RENDER_SCRIPT,
        VERIFY_SCRIPT,
    ]
    strict_patterns = (
        ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
        ("macos_home", re.compile(r"/Users/[A-Za-z0-9._-]+")),
        ("linux_home", re.compile(r"/home/[A-Za-z0-9._-]+")),
        ("hf_or_gh_token", re.compile(r"\b(?:hf_[A-Za-z0-9]{15,}|gh[pousr]_[A-Za-z0-9_]{15,}|sk-[A-Za-z0-9_-]{20,})\b")),
    )
    findings: List[str] = []
    for p in targets:
        text = p.read_text(encoding="utf-8")
        # For markdown docs, run the full verifier privacy check
        if p.suffix == ".md":
            findings.extend(verify_mod.check_privacy_and_secrets(p, text))
        # For all files (including Python scripts), ensure no real email/user path/token appears
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in strict_patterns:
                if pat.search(line):
                    findings.append(f"{p.name}:{lineno}: {label} leak")
    assert not findings, f"privacy/PII findings: {findings}"


def test_github_chromium_mathjax_p0_rules(tmp_path: Path):
    """Enforce GitHub Chromium MathJax P0 rules: zero $$, zero \\operatorname, <= 600 math-renderers."""
    # 1. Valid fenced ```math block + \mathrm passes cleanly
    good = tmp_path / "good.md"
    good_text = (
        "# Paper\n\n"
        "Inline $x_1$ and $`a_b`$ with $\\mathrm{Var}(X)$.\n\n"
        "```math\n"
        "p(x) = \\sigma\\!\\left(\\frac{z(x)}{\\mathrm{exp}(t)}\\right)\n"
        "```\n"
    )
    assert verify_mod.check_math_blocks(good, good_text) == []

    # 2. Forbidden $$ display math block rejected
    bad_dd = tmp_path / "bad_dd.md"
    errs_dd = verify_mod.check_math_blocks(bad_dd, "$$\ny = x^2\n$$\n")
    assert any("forbidden '$$' display math" in e for e in errs_dd)

    # 3. Forbidden \operatorname rejected in fenced math, inline math, and gh-markdown HTML
    bad_op = tmp_path / "bad_op.md"
    errs_op_fence = verify_mod.check_math_blocks(bad_op, "```math\n\\operatorname{Var}(x)\n```\n")
    assert any("forbidden '\\operatorname'" in e for e in errs_op_fence)
    errs_op_inline = verify_mod.check_math_blocks(bad_op, "Value $\\operatorname{logit}(p)$.\n")
    assert any("forbidden '\\operatorname'" in e for e in errs_op_inline)
    res_html_op = verify_mod.inspect_gh_markdown_html(
        bad_op,
        '<p><math-renderer class="js-inline-math">$\\operatorname{logit}(p)$</math-renderer></p>',
    )
    assert res_html_op["ok"] is False
    assert any("forbidden '\\operatorname'" in e for e in res_html_op["errors"])

    # 4. > 600 math-renderers rejected both offline and in gh-markdown HTML
    too_many = tmp_path / "too_many.md"
    errs_cap = verify_mod.check_math_blocks(too_many, "\n".join(f"Item $x_{i}$." for i in range(605)))
    assert any("math_renderer budget exceeded" in e for e in errs_cap)
    html_cap = "<p>" + "".join('<math-renderer class="js-inline-math">$x$</math-renderer>' for _ in range(601)) + "</p>"
    res_html_cap = verify_mod.inspect_gh_markdown_html(too_many, html_cap)
    assert res_html_cap["ok"] is False
    assert res_html_cap["total_math_renderers"] == 601
    assert any("exceeds cap 600" in e for e in res_html_cap["errors"])


@pytest.mark.parametrize("name", ["paper_v2.md", "RESULTS_P2.md"])
def test_h2_heading_has_plain_text_permalink_label(name):
    # GitHub copies the original heading into the permalink's aria-label.
    lines = (REPO_ROOT / "docs/phase2" / name).read_text(encoding="utf-8").splitlines()
    headings = [s for s in lines if s.startswith("##") and "Bidirectional Multi-Dose Paraphrase Survival" in s]
    assert len(headings) == 1
    assert "(k = 0 to 4)" in headings[0]


def test_committed_phase2_docs_match_renderer_verifier_and_manifest():
    """Guard real committed Phase 2 docs against template/prose drift, broken numbers, and manifest mismatch."""
    import hashlib
    import shutil
    from parsec import manifest as p_manifest

    summary_path = REPO_ROOT / "results" / "phase2" / "summary_p2.json"
    manifest_path = REPO_ROOT / "results" / "phase2" / "manifest_p2.json"
    if not summary_path.is_file():
        pytest.skip("committed results/phase2/summary_p2.json not present")

    # 1. Deterministic render parity: committed docs/phase2/{RESULTS_P2,paper_v2}.md == render_paper_p2.py output
    import tempfile
    sibling_dir = Path(tempfile.mkdtemp(dir=REPO_ROOT / "docs", prefix="_pytest_render_"))
    try:
        rc = render_mod.main([
            "--summary", str(summary_path),
            "--out-dir", str(sibling_dir),
            "--templates-dir", str(TEMPLATES_DIR),
            "--quiet",
        ])
        assert rc == 0
        for name in ("RESULTS_P2.md", "paper_v2.md"):
            committed = (REPO_ROOT / "docs" / "phase2" / name).read_bytes()
            fresh = (sibling_dir / name).read_bytes()
            assert committed == fresh, f"docs/phase2/{name} drifted from render_paper_p2.py output"
    finally:
        shutil.rmtree(sibling_dir, ignore_errors=True)

    # 2. Strict offline verification across all 5 committed Phase 2 / README docs
    rep = verify_mod.verify_documents(
        summary_path,
        [
            REPO_ROOT / "docs" / "phase2" / "RESULTS_P2.md",
            REPO_ROOT / "docs" / "phase2" / "paper_v2.md",
            README_PATH,
            PREREG_P2_PATH,
            PRIOR_ART_P2_PATH,
        ],
    )
    assert rep["ok"] is True, rep["errors"]

    # 3. Cross-check key Phase 2 README numbers against committed summary_p2.json
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    readme_txt = README_PATH.read_text(encoding="utf-8")
    m42 = summary["runs"]["mbert_large_clean_fit_s42"]
    k42 = summary["runs"]["kev_fitted_clean_fit_s42"]
    h4 = summary["h4_velocity"]
    expected_readme_tokens = [
        f"{m42['h1_strata']['eval_clean_id']['ece_db']:.4f}",
        f"{m42['h1_strata']['eval_dipper_paraphrase']['ece_db']:.4f}",
        f"{k42['h1_strata']['eval_clean_id']['auroc']:.4f}",
        f"{k42['h1_strata']['eval_clean_id']['ece_db']:.4f}",
        f"{m42['h2_survival']['by_calibrator']['dqats']['overall_ood_traj']['ece_db']:.4f}",
        f"{m42['h3_conformal']['h3a_esl_fairness']['variants']['ss_mcp_h3a']['neg_ctrl_fpr']:.4f}",
        f"{summary['gates']['P2-F4']['evidence']['ss_mcp_esl_vs_native_gap_signed']:+.4f}",
        f"{m42['h3_conformal']['h3a_esl_fairness']['variants']['ss_wcp_full']['worst_esl_fpr']:.4f}",
        f"{m42['h3_conformal']['h3b_shift_coverage']['rate_100pct']['variants']['ss_wcp_full']['aurc']:.4f}",
        f"{h4['pilot_auroc']:.4f}",
        f"{summary['gates']['P2-F7']['evidence']['tracked_results_phase2_mb']:.2f}",
    ]
    for tok in expected_readme_tokens:
        assert tok in readme_txt, f"expected summary_p2.json metric {tok!r} in README.md"

    # 3b. Cross-check signed gap, K=1 count, and P2-F7 sub-check separation in rendered paper_v2.md
    paper_txt = (REPO_ROOT / "docs" / "phase2" / "paper_v2.md").read_text(encoding="utf-8")
    assert f"{summary['gates']['P2-F4']['evidence']['ss_mcp_esl_vs_native_gap_signed']:+.4f}" in paper_txt
    assert "`19` of `19` `SS-MCP` runs fall back to `K = 1`" in paper_txt
    assert "`pure_numpy_core=true`" in paper_txt and "`storage_hygiene_ok=false`" in paper_txt

    # 4. Archived manifest_p2.json self-hash, summary SHA-256, and figure digests
    assert p_manifest.verify_manifest(manifest_path), "manifest_p2.json self-hash failed"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert m["summary_sha256"] == hashlib.sha256(summary_path.read_bytes()).hexdigest()
    root = summary_path.parent
    for section, directory, pattern, count in (
        ("figures", root / "figures", "fig*.*", 8),
        ("tables", root, "table_*.md", 4),
        ("csv_tables", root, "tables/table_*.csv", 8),
        ("inputs", root / "predictions", "*.npz", 23),
    ):
        paths = {p.relative_to(directory).as_posix(): p for p in directory.glob(pattern)}
        assert len(paths) == count and paths.keys() == m[section].keys(), section
        for name, path in paths.items():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            assert digest.hexdigest() == m[section][name], name


def test_reconciled_claims_and_generated_labels_offline_temp_render(tmp_path: Path):
    """Offline temp-render regression guard for reconciled Phase 2 claims & generated labels."""
    ws = _setup_workspace(tmp_path, h4_killed=False, short_fig_names=False)
    rc1 = render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ])
    assert rc1 == 0
    results_md = ws["out_dir"] / "RESULTS_P2.md"
    paper_md = ws["out_dir"] / "paper_v2.md"
    snap_res, snap_pap = results_md.read_bytes(), paper_md.read_bytes()

    rc2 = render_mod.main([
        "--summary", str(ws["summary"]),
        "--out-dir", str(ws["out_dir"]),
        "--templates-dir", str(TEMPLATES_DIR),
        "--quiet",
    ])
    assert rc2 == 0
    assert results_md.read_bytes() == snap_res
    assert paper_md.read_bytes() == snap_pap

    res_txt = results_md.read_text(encoding="utf-8")
    pap_txt = paper_md.read_text(encoding="utf-8")
    readme_txt = README_PATH.read_text(encoding="utf-8")

    # Structural, math, placeholder, link, and privacy checks on temp-rendered docs + README
    for p, txt in ((results_md, res_txt), (paper_md, pap_txt), (README_PATH, readme_txt)):
        assert verify_mod.check_placeholders(p, txt) == []
        assert verify_mod.check_privacy_and_secrets(p, txt) == []
        _, tbl_errs = verify_mod.parse_and_validate_gfm_tables(p, txt)
        assert tbl_errs == []
        assert verify_mod.check_math_blocks(p, txt) == []
        assert verify_mod.check_links_and_figures(p, txt) == []
    assert verify_mod.verify_readme_phase1_preservation(README_PATH, readme_txt) == []

    # (1) H3b & defense_pareto threshold mismatch (p_dqats at Global T-scaling tau_cal; ranking only)
    for txt in (res_txt, pap_txt):
        assert "tau_cal" in txt and "tau_dq" in txt
        assert "defense_pareto" in txt
        assert "ranking only under that" in txt
    assert "defense_pareto" in readme_txt and "tau_cal" in readme_txt

    # (2) length_mcp_2505_05084 is an abstaining SSWCP proxy, not forced-binary LengthBinnedMCP
    for txt in (res_txt, pap_txt, readme_txt):
        assert "abstaining `SSWCP` proxy" in txt
        assert "LengthBinnedMCP" in txt
        assert "small-bin unbounded" in txt
    assert "Implemented directly as PARSEC-v2's head-to-head H3a ablation" not in pap_txt

    # (3) Empirical weight-deviation diagnostic wording & table label (no Barber coverage bound claim)
    for txt in (res_txt, pap_txt):
        assert "Weight TV Diag" in txt
        assert "| TV Bound |" not in txt
        assert "empirical weight-deviation diagnostic" in txt
        assert "Barber TV shift bound" not in txt
        assert "Barber (`arXiv:2202.13415`) TV bound" not in txt
        assert "bounded explicitly via Barber" not in txt
    assert "Barber TV bound" not in readme_txt
    assert "empirical weight-deviation diagnostic" in readme_txt

    # (4) H4 single-pass RAID labels, calib_vel disjointness vs pilot overlap, RMS & in-sample tau
    for txt in (res_txt, pap_txt):
        assert "Rel 1-Pass RAID ECE Cut" in txt
        assert "Abs 1-Pass RAID ECE Gain" in txt
        assert "Rel k2 ECE Cut" not in txt
        assert "Abs k2 ECE Gain" not in txt
        assert "Evaluated on disjoint calib_vel" not in txt
        assert "Calibrated on source_id-disjoint calib_vel" in txt
        assert "Burst-1 1,000-doc pilot overlaps eval_vel." in txt
        assert "dose_targets=None" in txt
        assert "in-sample on" in txt and "calib_vel" in txt
    assert "dose_targets=None" in readme_txt and "in-sample on `calib_vel`" in readme_txt

    # (5) P2-F1 ID-only vs mixed ID+OOD DIPPER composition & W3/W4 runtime-cap / warm-start uncertainty
    for txt in (res_txt, pap_txt, readme_txt):
        assert "ID generators only" in txt
        assert "mixed ID + OOD generators" in txt
        assert "strict=False" in txt
        assert "unrecorded" in txt

    # Optional offline temp-render parity against real archived summary_p2.json (writes strictly to tmp_path)
    real_summary = REPO_ROOT / "results" / "phase2" / "summary_p2.json"
    if real_summary.is_file():
        real_ws = tmp_path / "real_ws"
        real_sum_copy = real_ws / "results" / "phase2" / "summary_p2.json"
        real_sum_copy.parent.mkdir(parents=True, exist_ok=True)
        real_sum_copy.write_bytes(real_summary.read_bytes())
        real_out = real_ws / "docs" / "phase2"
        rc_real = render_mod.main([
            "--summary", str(real_sum_copy),
            "--out-dir", str(real_out),
            "--templates-dir", str(TEMPLATES_DIR),
            "--quiet",
        ])
        assert rc_real == 0
        real_res = (real_out / "RESULTS_P2.md").read_text(encoding="utf-8")
        real_pap = (real_out / "paper_v2.md").read_text(encoding="utf-8")
        for p, txt in ((real_out / "RESULTS_P2.md", real_res), (real_out / "paper_v2.md", real_pap)):
            assert verify_mod.check_placeholders(p, txt) == []
            assert verify_mod.check_privacy_and_secrets(p, txt) == []
            _, tbl_errs = verify_mod.parse_and_validate_gfm_tables(p, txt)
            assert tbl_errs == []
            assert verify_mod.check_math_blocks(p, txt) == []
        assert "Weight TV Diag" in real_res and "Weight TV Diag" in real_pap
        assert "Rel 1-Pass RAID ECE Cut" in real_res and "Abs 1-Pass RAID ECE Gain" in real_pap
        assert "Calibrated on source_id-disjoint calib_vel (n=2000) -> eval_vel (n=6000); Burst-1 1,000-doc pilot overlaps eval_vel." in real_res
