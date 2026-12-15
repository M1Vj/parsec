"""Tests for deterministic Phase 2 reporting plane (parsec-report-v2)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from parsec.manifest import emit_manifest, verify_manifest, write_manifest
from parsec.report_p2 import (
    REPORT_P2_CONTRACT,
    Phase2ReportError,
    build_parser,
    build_phase2_report,
    evaluate_phase2_gates,
    main,
)


def _write_synthetic_p2_dir(pred_dir: Path) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Main clean slice
    n = 120
    y = rng.integers(0, 2, size=n)
    p = np.clip(np.where(y == 1, 0.88, 0.12) + rng.normal(0.0, 0.08, n), 0.01, 0.99)
    sids = np.repeat(np.arange(30), 4)
    np.savez(
        pred_dir / "main__mbert_large__clean__seed42.npz",
        slice_type="main",
        backbone="mbert_large",
        regime="clean_fit",
        condition="clean",
        seed=42,
        calibrator="global_temp",
        y_true=y,
        y_prob=p,
        source_ids=sids,
        tau=0.65,
    )

    # 2. ESL slice with groups and abstention
    groups = np.array(["native"] * 60 + ["esl_cefr_a"] * 60)
    abst = np.array([False] * 60 + [i % 4 == 0 for i in range(60)])
    np.savez(
        pred_dir / "esl__mbert_large__ss_mcp__seed42.npz",
        slice_type="esl",
        backbone="mbert_large",
        defense="ss_mcp",
        condition="wi_locness",
        seed=42,
        ref_group="native",
        y_true=y,
        y_prob=p,
        groups=groups,
        abstain=abst,
        tau=0.65,
    )

    # 3. Survival slice with d_hat and dose_k_arr
    dose_k_arr = np.tile(np.arange(5, dtype=float), n // 5)
    d_hat = dose_k_arr + rng.normal(0.0, 0.25, size=n)
    np.savez(
        pred_dir / "survival__mbert_large__olmo2__dqats__seed42.npz",
        slice_type="survival",
        backbone="mbert_large",
        paraphraser="olmo2_7b",
        calibrator="dqats",
        dose_k=2,
        seed=42,
        y_true=y,
        y_prob=p,
        d_hat=d_hat,
        dose_k_arr=dose_k_arr,
        tau=float("inf"),  # verifies unbounded tau JSON encoding
    )

    # 4. Defense slice with sets & shift diagnostics
    sets = np.column_stack([p <= 0.7, p >= 0.3])
    np.savez(
        pred_dir / "defense__mbert_large__ss_wcp__seed42.npz",
        slice_type="defense",
        backbone="mbert_large",
        defense="ss_wcp",
        condition="paraphrase_k1",
        stream_mix="mixed_30",
        seed=42,
        y_true=y,
        y_prob=p,
        sets=sets,
        abstain=(sets.sum(axis=1) != 1),
        n_eff_ratio=0.42,
        tv_bound=0.28,
        unbounded_frac=0.0,
    )


def test_build_phase2_report_byte_deterministic_and_manifest_verified(tmp_path: Path):
    pred_dir = tmp_path / "preds"
    _write_synthetic_p2_dir(pred_dir)

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    s1 = build_phase2_report(pred_dir, out1, bootstrap_resamples=150)
    s2 = build_phase2_report(pred_dir, out2, bootstrap_resamples=150)

    assert s1 == s2
    assert s1["contract"] == REPORT_P2_CONTRACT
    assert s1["counts"]["total_cells"] == 4

    expected_files = [
        "summary_p2.json",
        "table_main.md",
        "table_esl.md",
        "table_survival.md",
        "table_defenses.md",
        "manifest_p2_report.json",
    ]
    for fname in expected_files:
        p1 = out1 / fname
        p2 = out2 / fname
        assert p1.is_file()
        # Wall-clock-free byte-identical output across repeated runs
        assert p1.read_bytes() == p2.read_bytes()

    # Manifest verifies cleanly via parsec.manifest.verify_manifest
    assert verify_manifest(out1 / "manifest_p2_report.json") is True

    # Strict JSON (no NaN/Infinity) & unbounded tau sentinel honored
    parsed = json.loads((out1 / "summary_p2.json").read_text(encoding="utf-8"))
    surv = [c for c in parsed["cells"] if c["slice_type"] == "survival"][0]
    assert surv["transferred_tau"] == {"tau": None, "tau_unbounded": True}
    assert surv["dose_spearman_rho"] > 0.80

    # Gates report not_yet_run cleanly when no gate inputs are supplied
    assert all(parsed["gates"][f"P2-F{i}"]["status"] == "not_yet_run" for i in range(1, 8))


def test_evaluate_phase2_gates_pass_kill_fail_and_holm_bonferroni():
    gate_inputs_pass = {
        "p_values": {"P2-F1": 0.001, "P2-F3": 0.002, "P2-F4": 0.003, "P2-F5": 0.004, "P2-F6": 0.005},
        "P2-F1": {"clean_best_ece_db": 0.03, "mbert_para_ece_db": 0.22, "mbert_para_risk_1pct": 0.18, "mbert_clean_risk_1pct": 0.02},
        "P2-F2": {"kev_clean_auroc": 0.95, "kev_clean_ece_db": 0.04, "kev_ood_tpr_1pct": 0.80, "mbert_ood_tpr_1pct": 0.83},
        "P2-F3": {"rel_ece_vs_temp": 0.42, "rel_brier_vs_temp": 0.35, "rel_ece_vs_static_qats": 0.18, "clean_ece_drift": 0.004, "dose_spearman_rho": 0.65, "monotonic_abstention_k12": True},
        "P2-F4": {"rel_gap_reduction": 0.62, "beats_length_mcp": True, "p_comparator": "length_mcp_2505_05084", "worst_esl_fpr": 0.018, "clean_ai_tpr_loss": 0.04, "neg_ctrl_abstention": 0.06, "neg_ctrl_fpr": 0.010},
        "P2-F5": {"cov_pure_100": 0.90, "cov_mixed_30": 0.91, "cov_mixed_10": 0.90, "min_n_eff_ratio": 0.35, "rel_aurc_vs_mahalanobis": 0.24},
        "P2-F6": {"pilot_auroc": 0.72, "rel_esl_fpr_reduction": 0.45, "rel_k2_ece_reduction": 0.30, "abs_k2_ece_gain": 0.04},
        "P2-F7": {"phase1_frozen_clean": True, "pytest_passed": True, "pure_numpy_core": True, "storage_hygiene_ok": True},
    }
    gates, holm = evaluate_phase2_gates([], gate_inputs=gate_inputs_pass)
    for i in range(1, 8):
        assert gates[f"P2-F{i}"]["status"] == "pass"
    assert all(holm["reject"].values())

    # A contrast with Global Split cannot establish superiority over Length-MCP.
    f4 = gate_inputs_pass["P2-F4"]
    for inputs in (
        {"P2-F4": f4},
        {**gate_inputs_pass, "P2-F4": {**f4, "p_comparator": "global_split"}},
        {**gate_inputs_pass, "P2-F4": {**f4, "beats_length_mcp": "false"}},
    ):
        assert evaluate_phase2_gates([], inputs)[0]["P2-F4"]["status"] == "fail"

    # Kill scenarios
    gate_inputs_kill = {
        "P2-F1": {"clean_best_ece_db": 0.02, "mbert_para_ece_db": 0.04, "mbert_para_risk_1pct": 0.05},
        "P2-F2": {"kev_clean_auroc": 0.90, "kev_clean_ece_db": 0.08, "kev_ood_tpr_1pct": 0.50, "mbert_ood_tpr_1pct": 0.85},
        "P2-F3": {"rel_ece_vs_temp": 0.35, "rel_brier_vs_temp": 0.35, "rel_ece_vs_static_qats": 0.05, "clean_ece_drift": 0.005, "dose_spearman_rho": 0.20, "monotonic_abstention_k12": True},
        "P2-F4": {"rel_gap_reduction": 0.60, "beats_length_mcp": True, "worst_esl_fpr": 0.040, "clean_ai_tpr_loss": 0.05, "neg_ctrl_abstention": 0.20, "neg_ctrl_fpr": 0.01},
        "P2-F5": {"cov_pure_100": 0.89, "cov_mixed_30": 0.90, "cov_mixed_10": 0.90, "min_n_eff_ratio": 0.05, "rel_aurc_vs_mahalanobis": 0.20},
        "P2-F6": {"pilot_auroc": 0.55},
        "P2-F7": {"phase1_frozen_clean": False, "pytest_passed": True, "pure_numpy_core": True},
    }
    gates_k, _ = evaluate_phase2_gates([], gate_inputs=gate_inputs_kill)
    for i in range(1, 7):
        assert gates_k[f"P2-F{i}"]["status"] == "kill"
    assert gates_k["P2-F7"]["status"] == "fail"


def test_cli_main_success_and_error_exit_code(tmp_path: Path, capsys):
    pred_dir = tmp_path / "preds"
    _write_synthetic_p2_dir(pred_dir)
    out_dir = tmp_path / "out"

    rc = main(["--predictions", str(pred_dir), "--out", str(out_dir), "--bootstrap-resamples", "120", "--quiet"])
    assert rc == 0
    assert (out_dir / "summary_p2.json").is_file()

    # Missing dir returns exit 2 cleanly without traceback
    rc_bad = main(["--predictions", str(tmp_path / "does_not_exist"), "--out", str(out_dir)])
    assert rc_bad == 2
    assert "parsec-report-v2: error:" in capsys.readouterr().err


def test_sha256_manifest_integrity_and_tamper_detection(tmp_path: Path):
    """Verify every output artifact & input .npz SHA-256 matches disk, and tampering fails verify_manifest."""
    pred_dir = tmp_path / "preds"
    _write_synthetic_p2_dir(pred_dir)
    out_dir = tmp_path / "out"
    build_phase2_report(pred_dir, out_dir, bootstrap_resamples=120)

    manifest_path = out_dir / "manifest_p2_report.json"
    assert verify_manifest(manifest_path) is True
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Every output artifact and input .npz recorded in manifest matches its actual on-disk SHA-256
    output_cells = [c for c in manifest["cells"] if c["source_split"] == "output_artifact"]
    input_cells = [c for c in manifest["cells"] if c["source_split"].startswith("input_")]
    assert len(output_cells) == 5
    assert len(input_cells) == 4

    for cell in output_cells:
        fpath = out_dir / cell["attack"]
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == cell["sha256"]
        assert fpath.stat().st_size == cell["size_bytes"]

    for cell in input_cells:
        fpath = pred_dir / cell["attack"]
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == cell["sha256"]

    # Tampering top-level manifest_sha256 fails verification
    bad_top = tmp_path / "bad_top.json"
    m_top = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_top["manifest_sha256"] = "0" * 64
    bad_top.write_text(json.dumps(m_top), encoding="utf-8")
    assert verify_manifest(bad_top) is False

    # Tampering a cell field while recomputing only top-level hash fails per-cell content_hash check
    bad_cell = tmp_path / "bad_cell.json"
    m_cell = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_cell["cells"][0]["sha256"] = "f" * 64
    bad_cell.write_text(json.dumps(m_cell), encoding="utf-8")
    assert verify_manifest(bad_cell) is False

    # Direct parsec.manifest canonical order-invariance across shuffled input cells
    cells_a = [
        {"source_config": "c", "source_split": "s", "attack": "a2", "sha256": "2" * 64},
        {"source_config": "c", "source_split": "s", "attack": "a1", "sha256": "1" * 64},
    ]
    m1 = emit_manifest(cells_a, corpus={"v": 2}, splits_ref={"seed": 0})
    m2 = emit_manifest(list(reversed(cells_a)), corpus={"v": 2}, splits_ref={"seed": 0})
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    p_m1 = write_manifest(m1, tmp_path / "m1.json")
    p_m2 = write_manifest(m2, tmp_path / "m2.json")
    assert p_m1.read_bytes() == p_m2.read_bytes()
    assert verify_manifest(p_m1) is True


def test_report_p2_gates_autodiscovery_negative_control_and_validation(tmp_path: Path):
    """Auto-discover gates_inputs.json, render negative_control slice, and reject malformed archives."""
    pred_dir = tmp_path / "preds"
    _write_synthetic_p2_dir(pred_dir)

    # Add negative_control slice
    rng = np.random.default_rng(7)
    y_nc = np.zeros(40, dtype=int)
    p_nc = rng.uniform(0.01, 0.30, size=40)
    np.savez(
        pred_dir / "negative_control__mbert_large__ss_mcp__seed42.npz",
        slice_type="negative_control",
        backbone="mbert_large",
        defense="ss_mcp",
        condition="abstracts",
        seed=42,
        y_true=y_nc,
        y_prob=p_nc,
        groups=np.array(["abstracts"] * 20 + ["poetry"] * 20),
        abstain=np.zeros(40, dtype=bool),
        tau=0.65,
    )
    # Add gates_inputs.json for auto-discovery
    (pred_dir / "gates_inputs.json").write_text(
        json.dumps({"P2-F7": {"phase1_frozen_clean": True, "pytest_passed": True, "pure_numpy_core": True}}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    summary = build_phase2_report(pred_dir, out_dir, bootstrap_resamples=120)
    assert summary["counts"]["negative_control"] == 1
    # Missing storage evidence cannot establish the preregistered size limit.
    assert summary["gates"]["P2-F7"]["status"] == "fail"
    assert "negative_control" in (out_dir / "table_esl.md").read_text(encoding="utf-8")

    # Parser entrypoint check
    parser = build_parser()
    assert parser.prog == "parsec-report-v2"

    # Empty dir raises Phase2ReportError
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(Phase2ReportError, match="no \\*\\.npz"):
        build_phase2_report(empty_dir, tmp_path / "out_empty", bootstrap_resamples=120)

    # Bootstrap resamples < 100 raises Phase2ReportError
    with pytest.raises(Phase2ReportError, match="bootstrap_resamples"):
        build_phase2_report(pred_dir, tmp_path / "out_b", bootstrap_resamples=50)

    # Malformed archives raise Phase2ReportError
    bad_dir = tmp_path / "bad_missing"
    bad_dir.mkdir()
    np.savez(bad_dir / "bad.npz", y_true=np.array([0, 1]))
    with pytest.raises(Phase2ReportError, match="y_prob"):
        build_phase2_report(bad_dir, tmp_path / "out_bad1", bootstrap_resamples=120)

    bad_prob_dir = tmp_path / "bad_prob"
    bad_prob_dir.mkdir()
    np.savez(bad_prob_dir / "bad.npz", y_true=np.array([0, 1]), y_prob=np.array([0.2, 1.5]))
    with pytest.raises(Phase2ReportError, match="outside"):
        build_phase2_report(bad_prob_dir, tmp_path / "out_bad2", bootstrap_resamples=120)

    bad_slice_dir = tmp_path / "bad_slice"
    bad_slice_dir.mkdir()
    np.savez(
        bad_slice_dir / "bad.npz",
        slice_type="bogus",
        y_true=np.array([0, 1]),
        y_prob=np.array([0.2, 0.8]),
    )
    with pytest.raises(Phase2ReportError, match="unknown slice_type"):
        build_phase2_report(bad_slice_dir, tmp_path / "out_bad3", bootstrap_resamples=120)
