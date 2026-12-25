"""Focused lightweight tests for the read-only PARSEC Phase 2 archive audit."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from parsec.report_p2 import validate_gfm_markdown
from parsec.shift_conformal import LengthBinnedMCP, SSWCP, barber_tv_bound

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_SCRIPT = REPO_ROOT / "experiments" / "phase2" / "audit_archive_p2.py"
SUMMARY_PATH = REPO_ROOT / "results" / "phase2" / "summary_p2.json"
MANIFEST_PATH = REPO_ROOT / "results" / "phase2" / "manifest_p2.json"
PRED_DIR = REPO_ROOT / "results" / "phase2" / "predictions"
AUDIT_DOC = REPO_ROOT / "docs" / "phase2" / "ARCHIVE_AUDIT.md"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("audit_archive_p2_test_mod", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def audit_mod():
    return _load_audit_module()


@pytest.fixture(scope="module")
def archived_summary() -> Dict[str, Any]:
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def archived_manifest() -> Dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Binary conformal set decomposition (unit + archive)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("abstain", "mean_size", "exp_p0", "exp_p1", "exp_p2"),
    [
        (0.0, 1.0, 0.0, 1.0, 0.0),          # all singletons
        (0.25, 0.75, 0.25, 0.75, 0.0),      # pure empty abstention (tau < 0.5)
        (0.20, 1.20, 0.0, 0.80, 0.20),      # pure ambiguous abstention (tau > 0.5)
        (0.30, 1.10, 0.10, 0.70, 0.20),     # mixed empty + ambiguous
        (1.0, 0.0, 1.0, 0.0, 0.0),          # 100% empty
        (1.0, 2.0, 0.0, 0.0, 1.0),          # 100% ambiguous
    ],
)
def test_decompose_binary_set_rates_exact_identities(
    audit_mod, abstain: float, mean_size: float, exp_p0: float, exp_p1: float, exp_p2: float
) -> None:
    res = audit_mod.decompose_binary_set_rates(abstain, mean_size)
    assert res["valid"] is True
    assert res["violations"] == []
    assert res["empty_rate"] == pytest.approx(exp_p0, abs=1e-12)
    assert res["singleton_rate"] == pytest.approx(exp_p1, abs=1e-12)
    assert res["ambiguous_rate"] == pytest.approx(exp_p2, abs=1e-12)
    assert res["simplex_sum"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("abstain", "mean_size"),
    [
        (0.10, 1.25),          # |mu - 1| = 0.25 > a = 0.10 (impossible)
        (0.10, 0.80),          # |mu - 1| = 0.20 > a = 0.10 (impossible)
        (-0.05, 1.0),          # negative abstain
        (1.05, 1.0),           # abstain > 1
        (0.5, -0.1),           # mean_size < 0
        (0.5, 2.1),            # mean_size > 2
        (float("nan"), 1.0),   # NaN
        (0.2, float("inf")),   # inf
    ],
)
def test_decompose_binary_set_rates_rejects_invalid(
    audit_mod, abstain: float, mean_size: float
) -> None:
    res = audit_mod.decompose_binary_set_rates(abstain, mean_size)
    assert res["valid"] is False
    assert len(res["violations"]) >= 1


def test_archive_binary_set_decomposition_all_valid_and_primary_empty(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    res = audit_mod.audit_binary_set_decomposition(archived_summary)
    assert res["checks_ok"] is True
    assert res["total_cells"] == 285
    assert res["valid_cells"] == 285
    assert res["invalid_cells"] == []
    assert res["primary_four_variants_all_empty_abstention"] is True

    sw100 = res["primary_detail"]["rate_100pct"]["ss_wcp_full"]
    assert sw100["empty_rate"] == pytest.approx(sw100["abstain_rate"], abs=1e-12)
    assert sw100["ambiguous_rate"] == pytest.approx(0.0, abs=1e-12)
    assert sw100["global_tau"] < 0.5


# ---------------------------------------------------------------------------
# 2. AURC attribution (primary 4-way tie + incremental gain vs global)
# ---------------------------------------------------------------------------

def test_archive_aurc_attribution_primary_tie_and_zero_incremental_gain(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    res = audit_mod.audit_aurc_attribution(archived_summary)
    assert res["checks_ok"] is True
    assert res["p2_f5_rel_aurc_matches_recomputed"] is True
    assert res["stored_rel_mismatches"] == []

    s100 = res["primary_streams"]["rate_100pct"]
    assert s100["n_stream"] == 2800
    assert s100["four_variant_tie"] is True
    assert s100["four_variant_max_spread"] == pytest.approx(0.0, abs=1e-15)
    assert s100["ss_wcp_incremental_gain_vs_global_abs"] == pytest.approx(0.0, abs=1e-15)
    assert s100["ss_wcp_incremental_gain_vs_global_rel"] == pytest.approx(0.0, abs=1e-15)
    assert s100["variants"]["ss_wcp_full"]["rel_gain_vs_mahalanobis"] == pytest.approx(
        0.18639941879774508, abs=1e-12
    )
    assert s100["variants"]["global_split"]["rel_gain_vs_mahalanobis"] == pytest.approx(
        0.18639941879774508, abs=1e-12
    )

    cross_100 = res["cross_run_summary"]["rate_100pct"]
    assert cross_100["n_runs"] == 19
    assert cross_100["n_global_eq_ss_mcp"] == 19
    assert cross_100["n_ps_wcp_eq_ss_wcp"] == 19
    assert cross_100["n_four_way_tie"] == 12
    assert cross_100["max_abs_diff_ss_wcp_vs_global"] < 2e-6
    assert cross_100["max_rel_diff_ss_wcp_vs_global"] < 5e-6


# ---------------------------------------------------------------------------
# 3. H4 test direction & K=1 fallback
# ---------------------------------------------------------------------------

def test_archive_h4_direction_detects_degradation_and_preserves_kill(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    res = audit_mod.audit_h4_direction(archived_summary)
    assert res["checks_ok"] is True
    assert res["diff_consistent"] is True
    assert res["para_ece_vel"] > res["para_ece_base"]
    assert res["diff_vel_minus_base"] == pytest.approx(0.006935391843576111, abs=1e-12)
    assert res["ci_95_vel_minus_base"][0] > 0.0
    assert res["p_greater_vel_worse"] < 0.001
    assert res["p_less_vel_better"] == pytest.approx(1.0, abs=1e-12)
    assert res["gate_uses_two_sided_p"] is True
    assert res["direction_is_degradation"] is True
    assert res["holm_rejects_in_degradation_direction"] is True
    assert res["formal_kill_preserved"] is True
    assert res["gate_status"] == "kill"


def test_archive_k1_fallback_universal_across_19_runs(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    res = audit_mod.audit_k1_fallback(archived_summary)
    assert res["checks_ok"] is True
    assert res["n_runs"] == 19
    assert res["total_guard_instances"] == 152
    assert res["fallback_to_k1_instances"] == 152
    assert res["universal_k1_fallback"] is True
    assert res["non_k1_instances"] == []
    assert res["candidate_effective_k_unique"] == {"4": [1], "6": [1]}
    assert res["h3b_ss_mcp_identical_to_global"] == 57
    assert res["h3b_ss_wcp_identical_to_ps_wcp"] == 57


# ---------------------------------------------------------------------------
# 4. 23 NPZ metadata_json-only safety & audit (strict allow_pickle=False guard)
# ---------------------------------------------------------------------------

def test_npz_metadata_only_never_loads_large_arrays_and_enforces_no_pickle(
    audit_mod,
    archived_summary: Dict[str, Any],
    archived_manifest: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_np_load = np.load
    accessed_keys: List[tuple[str, str]] = []
    allow_pickle_flags: List[Any] = []

    class _StrictMetaOnlyNpz:
        def __init__(self, inner, fname: str):
            self._inner = inner
            self._fname = fname

        @property
        def files(self):
            return self._inner.files

        def __getitem__(self, key: str):
            accessed_keys.append((self._fname, key))
            if key != "metadata_json":
                raise AssertionError(
                    f"Forbidden large-array access on {self._fname}: key={key!r}"
                )
            return self._inner[key]

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self._inner.close()
            return False

    def _guarded_load(file, *args, **kwargs):
        allow_pickle_flags.append(kwargs.get("allow_pickle", "MISSING"))
        assert kwargs.get("allow_pickle") is False, "np.load must explicitly set allow_pickle=False"
        inner = real_np_load(file, *args, **kwargs)
        return _StrictMetaOnlyNpz(inner, Path(file).name)

    monkeypatch.setattr(audit_mod.np, "load", _guarded_load)

    res = audit_mod.audit_npz_metadata_only(
        PRED_DIR, manifest=archived_manifest, summary=archived_summary
    )
    assert res["checks_ok"] is True
    assert res["n_npz_total"] == 23
    assert res["n_backbone_npz"] == 19
    assert res["n_h4_shard_npz"] == 4
    assert res["h4_total_docs_from_metadata"] == 8000
    assert res["manifest_inputs_match"] is True
    assert res["summary_meta_mismatches"] == []
    assert len(allow_pickle_flags) == 23
    assert all(flag is False for flag in allow_pickle_flags)
    assert len(accessed_keys) == 23
    assert all(k == "metadata_json" for _, k in accessed_keys)

    # Specific metadata findings verified from the 23 NPZ headers
    assert res["mbert_max_lengths"]["mbert_large_clean_fit_s2026"] == 1024
    for rid, ml in res["mbert_max_lengths"].items():
        if rid != "mbert_large_clean_fit_s2026":
            assert ml == 512
    assert res["incomplete_seed_groups"] == {"deberta_large_para_aug": [42]}
    assert res["barred_from_raid_ood_runs"] == ["ext_desklib"]
    assert res["inverted_label_fix_runs"] == ["ext_radar"]


def test_npz_metadata_only_flags_missing_metadata_without_touching_payload(
    audit_mod, tmp_path: Path
) -> None:
    p = tmp_path / "broken_run.npz"
    np.savez(p, logits=np.zeros(4, dtype=np.float32))
    res = audit_mod.audit_npz_metadata_only(tmp_path)
    assert res["checks_ok"] is False
    assert "broken_run.npz:missing_metadata_json" in res["errors"]


# ---------------------------------------------------------------------------
# 5. Archived correction vs new W7 rerun + CLI read-only + doc GFM hygiene
# ---------------------------------------------------------------------------

def test_archived_vs_rerun_boundaries_and_h2_comparator(
    audit_mod, archived_summary: Dict[str, Any], archived_manifest: Dict[str, Any]
) -> None:
    res = audit_mod.audit_archived_vs_rerun_and_comparators(
        archived_summary, manifest=archived_manifest, summary_path=SUMMARY_PATH
    )
    assert res["checks_ok"] is True
    assert res["summary_sha256_matches_manifest"] is True

    f4 = res["p2_f4_paired_comparator"]
    assert f4["archived_has_paired_diff_vs_length_mcp"] is False
    assert f4["archived_has_paired_diff_vs_global"] is True
    assert f4["archived_p_comparator"] == "global_split"
    assert f4["archived_beats_length_mcp"] is False
    assert f4["requires_new_w7_rerun_for_length_mcp_p"] is True

    f7_s = res["p2_f7_storage_snapshot"]
    assert f7_s["archived_storage_snapshot_commit"] == "06cf1fa1903f31f473579d9323ae6218b12a782b"
    assert f7_s["archived_tracked_results_phase2_bytes"] == 329653637
    assert f7_s["archived_storage_limit_bytes"] == 50000000
    assert f7_s["archived_storage_hygiene_ok"] is False

    f7_p = res["p2_f7_pytest_receipt"]
    assert f7_p["archived_pytest_verified"] is True
    assert f7_p["archived_pytest_passed"] is True
    assert f7_p["archived_pytest_returncode"] == 0

    h2_c = res["h2_temperature_comparator"]["by_calibrator"]
    assert h2_c["dqats"]["ood_traj_ece_db"] < h2_c["global_tscale"]["ood_traj_ece_db"]
    for stronger in ("spline", "isotonic", "platt", "dirichlet"):
        assert h2_c[stronger]["ood_traj_ece_db"] < h2_c["dqats"]["ood_traj_ece_db"]


def test_cli_json_and_text_strict_read_only(
    audit_mod, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_json = audit_mod.main(["--repo-root", str(REPO_ROOT), "--format", "json", "--strict"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["contract"] == "parsec-phase2-archive-audit-v1"
    assert payload["read_only"] is True
    assert payload["all_checks_ok"] is True

    rc_text = audit_mod.main(["--repo-root", str(REPO_ROOT), "--format", "text", "--strict"])
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "all_checks_ok : True" in out_text
    assert "4-variant tie    : True" in out_text


@pytest.mark.parametrize("inventory", [None, {}, {"inputs": {}}])
def test_strict_requires_archive_inventory(audit_mod, tmp_path, inventory, capsys):
    path = tmp_path / "manifest.json"
    if inventory is not None:
        path.write_text(json.dumps(inventory), encoding="utf-8")
    assert audit_mod.main(["--manifest", str(path), "--strict"]) == 1
    assert json.loads(capsys.readouterr().out)["all_checks_ok"] is False


def test_archive_audit_distinguishes_file_and_payload_digests() -> None:
    text = AUDIT_DOC.read_text(encoding="utf-8")
    for path in (SUMMARY_PATH, MANIFEST_PATH):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert f"| `{path.name}` file bytes | `{digest}` |" in text
    manifest = json.loads(MANIFEST_PATH.read_bytes())
    embedded = manifest.pop("manifest_sha256")
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == embedded
    assert f"excluding `manifest_sha256` | `{embedded}` |" in text


def test_archive_audit_markdown_is_gfm_valid() -> None:
    assert AUDIT_DOC.is_file()
    text = AUDIT_DOC.read_text(encoding="utf-8")
    violations = validate_gfm_markdown(text)
    assert violations == [], f"GFM violations in ARCHIVE_AUDIT.md: {violations}"


# ---------------------------------------------------------------------------
# 6. Issue 1: p_for_h3 threshold choice (Global T-scaling vs D-QATS)
# ---------------------------------------------------------------------------

def test_archive_p_for_h3_threshold_mismatch_facts_and_no_assumed_direction(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    res = audit_mod.audit_p_for_h3_threshold_mismatch(archived_summary)
    assert res["checks_ok"] is True
    assert res["violations"] == []
    assert res["n_runs"] == 19
    assert res["n_h2_available_runs"] == 19
    assert res["n_p_for_h3_is_dqats"] == 19
    assert res["n_tau_cal_matches_h2_tscale"] == 19
    assert res["n_tau_mismatch_runs"] == 19
    assert res["n_tau_dqats_gt_tscale"] == 5
    assert res["n_tau_dqats_lt_tscale"] == 14
    assert res["n_dp_mahal_matches_h3b_100_mahal"] == 19
    assert res["n_dp_dqats_aurc_lt_h3b_global"] == 10
    assert res["n_dp_dqats_aurc_gt_h3b_global"] == 9
    assert res["source_trace"]["corrected_aurc_direction_assumed"] is False

    pr = res["primary_run"]
    assert pr["p_for_h3_source"] == "p_dqats"
    assert pr["tau_tscale_1pct"] == pytest.approx(0.4219897871838652, abs=1e-12)
    assert pr["tau_dqats_1pct"] == pytest.approx(0.46322273151159477, abs=1e-12)
    assert pr["tau_diff_dqats_minus_tscale"] == pytest.approx(0.04123294432772956, abs=1e-12)
    assert pr["dp_mahal_matches_h3b_100"] is True

    assert res["max_abs_tau_diff"]["run_id"] == "deberta_large_clean_fit_s42"
    assert res["max_abs_tau_diff"]["tau_diff_dqats_minus_tscale"] == pytest.approx(
        -0.14793701755976274, abs=1e-12
    )
    assert res["min_abs_tau_diff"]["run_id"] == "zs_surprisal"
    assert res["min_abs_tau_diff"]["tau_diff_dqats_minus_tscale"] == pytest.approx(
        0.00031908642329470105, abs=1e-12
    )

    # Empirical sign split on identical-sort-order runs (global_split tau < 0.5)
    assert res["per_run"]["deberta_large_clean_fit_s1337"]["dp_dqats_minus_h3b_100_global_aurc"] < -0.2
    assert res["per_run"]["ext_desklib"]["dp_dqats_minus_h3b_100_global_aurc"] > 0.005


@pytest.mark.parametrize("tamper_mode", ["tau_mismatch", "mahal_mismatch", "missing_dqats", "nan_tau", "inf_aurc", "bool_tau"])
def test_p_for_h3_threshold_mismatch_flags_tampered_missing_and_nonfinite(
    audit_mod, archived_summary: Dict[str, Any], tamper_mode: str
) -> None:
    s = copy.deepcopy(archived_summary)
    pr = s["runs"]["mbert_large_clean_fit_s42"]
    if tamper_mode == "tau_mismatch":
        pr["tau_cal_1pct"]["tau"] = 0.50
    elif tamper_mode == "mahal_mismatch":
        pr["defense_pareto"]["risk_coverage_curves"]["mahalanobis_ood"]["aurc"] = 0.123456
    elif tamper_mode == "missing_dqats":
        del pr["h2_survival"]["by_calibrator"]["dqats"]
    elif tamper_mode == "nan_tau":
        pr["h2_survival"]["by_calibrator"]["dqats"]["tau_cal"]["tau"] = float("nan")
    elif tamper_mode == "inf_aurc":
        pr["defense_pareto"]["operating_points"]["dqats"]["aurc"] = float("inf")
    elif tamper_mode == "bool_tau":
        pr["tau_cal_1pct"]["tau"] = True

    res = audit_mod.audit_p_for_h3_threshold_mismatch(s)
    assert res["checks_ok"] is False
    assert len(res["violations"]) >= 1


# ---------------------------------------------------------------------------
# 7. Issue 2: length_mcp_2505_05084 is length-binned SSWCP, not forced-binary LengthBinnedMCP
# ---------------------------------------------------------------------------

def test_archive_length_mcp_variant_confirms_sswcp_and_reports_observed_rates(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    res = audit_mod.audit_length_mcp_variant(archived_summary)
    assert res["checks_ok"] is True
    assert res["violations"] == []
    assert res["n_runs"] == 19
    assert res["confirmed_sswcp_length_binned_h3a_runs"] == 19
    assert res["confirmed_sswcp_length_binned_h3b_cells"] == 57
    assert res["n_runs_with_nonzero_esl_abstain"] == 19
    assert res["n_runs_with_nonzero_esl_unbounded"] == 19
    assert res["confirmed_not_standalone_forced_binary"] is True

    h3a_s = res["h3a_length_mcp_summary"]
    assert h3a_s["n_strata_unique"] == [37]
    assert h3a_s["human_unbounded_strata_unique"] == [32]
    assert h3a_s["ai_unbounded_strata_unique"] == [31]
    assert h3a_s["either_unbounded_strata_unique"] == [32]
    assert h3a_s["esl_unbounded_frac_min"] == pytest.approx(5067.0 / 18132.0, abs=1e-12)
    assert h3a_s["esl_unbounded_frac_max"] == pytest.approx(5067.0 / 18132.0, abs=1e-12)

    pr_lm = res["primary_h3a_comparison"]["length_mcp_2505_05084"]
    assert pr_lm["sswcp_variant"] == "length_binned_mcp"
    assert pr_lm["n_strata"] == 37
    assert pr_lm["worst_esl_fpr"] == pytest.approx(0.7103896103896103, abs=1e-12)
    assert pr_lm["esl_abstain_rate"] == pytest.approx(0.3995698213103905, abs=1e-12)
    assert pr_lm["esl_unbounded_frac"] == pytest.approx(5067.0 / 18132.0, abs=1e-12)

    pr_ss = res["primary_h3a_comparison"]["ss_mcp_h3a"]
    assert pr_ss["worst_esl_fpr"] == pytest.approx(0.9477013267510028, abs=1e-12)
    assert pr_ss["esl_abstain_rate"] == pytest.approx(0.003088462386940216, abs=1e-12)
    assert pr_ss["esl_unbounded_frac"] == pytest.approx(0.0, abs=1e-12)

    pr_sw = res["primary_h3a_comparison"]["ss_wcp_full"]
    assert pr_sw["worst_esl_fpr"] == pytest.approx(0.05714285714285714, abs=1e-12)
    assert pr_sw["esl_abstain_rate"] == pytest.approx(0.8783366424001765, abs=1e-12)
    assert pr_sw["esl_unbounded_frac"] == pytest.approx(0.8877674829031547, abs=1e-12)

    assert res["h3b_length_mcp_summary_by_stream"]["rate_100pct"]["unbounded_strata_unique"] == [22]


def test_standalone_length_binned_mcp_vs_sswcp_length_mode_behavioral_contrast() -> None:
    """Confirm LengthBinnedMCP(human_only=True) forces binary output while SSWCP(use_length_mcp=True) abstains."""
    rng = np.random.default_rng(7)
    n_cal = 40
    p_cal = rng.uniform(0.05, 0.95, size=n_cal)
    y_cal = np.array([0] * 20 + [1] * 20)
    # Two bins (0 and 1); each has only 10 humans -> at alpha=0.01, (1+10)*0.99 > 10 -> tau = +inf
    lens_cal = np.array([50] * 10 + [150] * 10 + [50] * 10 + [150] * 10, dtype=float)
    p_eval = np.array([0.2, 0.8, 0.6, 0.9], dtype=float)
    lens_eval = np.array([40.0, 60.0, 140.0, 160.0])

    standalone = LengthBinnedMCP(bin_width=100).fit(
        p_cal, y_cal, lens_cal, alpha=0.01, human_only=True
    )
    pr_standalone = standalone.predict(p_eval, lens_eval)
    assert pr_standalone["abstain"].sum() == 0
    assert pr_standalone["unbounded_frac"] == pytest.approx(1.0)
    assert set(pr_standalone["pred"].tolist()).issubset({0, 1})

    sswcp_len = SSWCP(
        use_style_mondrian=False, use_length_mcp=True, use_density_weights=False
    ).fit_structure().calibrate(
        p_cal,
        y_cal,
        token_lengths_conf=lens_cal,
        alpha=0.01,
        class_conditional_human_alpha=0.01,
    )
    pr_sswcp = sswcp_len.predict(p_eval, token_lengths_eval=lens_eval)
    assert sswcp_len.variant_name == "length_binned_mcp"
    assert pr_sswcp["unbounded_frac"] == pytest.approx(1.0)
    assert np.all(pr_sswcp["abstain"])
    assert np.all(pr_sswcp["pred"] == -1)


@pytest.mark.parametrize("tamper_mode", ["wrong_variant", "guard_mismatch", "missing_strata", "nan_fpr", "oob_abstain"])
def test_length_mcp_variant_flags_tampered_missing_and_nonfinite(
    audit_mod, archived_summary: Dict[str, Any], tamper_mode: str
) -> None:
    s = copy.deepcopy(archived_summary)
    lm = s["runs"]["mbert_large_clean_fit_s42"]["h3_conformal"]["h3a_esl_fairness"]["variants"]["length_mcp_2505_05084"]
    if tamper_mode == "wrong_variant":
        lm["summary"]["use_length_mcp"] = False
    elif tamper_mode == "guard_mismatch":
        lm["p0_1_guard"]["esl_unbounded_frac"] = 0.0
    elif tamper_mode == "missing_strata":
        del lm["summary"]["strata_thresholds"]
    elif tamper_mode == "nan_fpr":
        lm["worst_esl_fpr"] = float("nan")
    elif tamper_mode == "oob_abstain":
        lm["esl_abstain_rate"] = 1.25

    res = audit_mod.audit_length_mcp_variant(s)
    assert res["checks_ok"] is False
    assert len(res["violations"]) >= 1


# ---------------------------------------------------------------------------
# 8. Issue 3: barber_tv_bound algebraic formula & H3b shortfall exceedance counts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "weights",
    [
        [1.0, 1.0, 1.0, 1.0],
        [5.0, 5.0, 5.0],
        [0.1, 1.0, 10.0, 2.5, 0.5],
        [0.0, 0.0, 1.0, 1.0],
        [0.1, 10.0],
    ],
)
def test_barber_tv_bound_exact_empirical_weight_tv_identity(audit_mod, weights: List[float]) -> None:
    w = np.asarray(weights, dtype=float)
    direct = audit_mod.compute_empirical_weight_tv(w)
    lib_val = barber_tv_bound(w)
    tv_unif = 0.5 * float(np.sum(np.abs(w / np.sum(w) - (1.0 / w.size))))
    assert direct == pytest.approx(lib_val, abs=1e-15)
    assert direct == pytest.approx(tv_unif, abs=1e-15)
    if np.all(w == w[0]):
        assert direct == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    "bad_weights",
    [
        [],
        [-0.1, 1.0],
        [0.0, 0.0],
        [1.0, float("nan")],
        [1.0, float("inf")],
    ],
)
def test_compute_empirical_weight_tv_rejects_invalid_and_nonfinite(
    audit_mod, bad_weights: List[float]
) -> None:
    with pytest.raises(ValueError):
        audit_mod.compute_empirical_weight_tv(bad_weights)


def test_archive_barber_tv_diagnostic_counts_and_denominators(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    res = audit_mod.audit_barber_tv_diagnostic(archived_summary)
    assert res["checks_ok"] is True
    assert res["violations"] == []
    assert res["formula_summary"]["is_formal_barber_exchangeability_bound"] is False

    assert res["total_cells"] == 285
    assert res["valid_cells"] == 285
    assert res["weighted_cells"] == 114
    assert res["unweighted_cells"] == 171

    assert res["exceed_all_cells"] == 165
    assert res["exceed_weighted_cells"] == 0
    assert res["exceed_unweighted_cells"] == 165
    assert res["exceed_all_rate"] == pytest.approx(165.0 / 285.0, abs=1e-12)
    assert res["exceed_weighted_rate"] == pytest.approx(0.0, abs=1e-12)
    assert res["exceed_unweighted_rate"] == pytest.approx(165.0 / 171.0, abs=1e-12)

    assert res["positive_shortfall_all_cells"] == 277
    assert res["positive_shortfall_weighted_cells"] == 112
    assert res["positive_shortfall_unweighted_cells"] == 165

    bv = res["by_variant"]
    assert bv["global_split"]["exceed_cells"] == 54
    assert bv["length_mcp_2505_05084"]["exceed_cells"] == 57
    assert bv["ss_mcp_h3a"]["exceed_cells"] == 54
    assert bv["ps_wcp_h3b"]["exceed_cells"] == 0
    assert bv["ss_wcp_full"]["exceed_cells"] == 0
    for unw in ("global_split", "length_mcp_2505_05084", "ss_mcp_h3a"):
        assert bv[unw]["tv_bound_max"] == pytest.approx(0.0, abs=1e-15)

    closest = res["weighted_closest_to_tv"]
    assert closest["run_id"] == "ext_desklib"
    assert closest["stream"] == "rate_30pct"
    assert closest["shortfall_minus_tv"] == pytest.approx(-0.03705636886548935, abs=1e-12)


@pytest.mark.parametrize("tamper_mode", ["unweighted_nonzero_tv", "tv_structure_mismatch", "missing_coverage", "nan_tv", "inf_alpha"])
def test_barber_tv_diagnostic_flags_tampered_missing_and_nonfinite(
    audit_mod, archived_summary: Dict[str, Any], tamper_mode: str
) -> None:
    s = copy.deepcopy(archived_summary)
    variants = s["runs"]["mbert_large_clean_fit_s42"]["h3_conformal"]["h3b_shift_coverage"]["rate_100pct"]["variants"]
    if tamper_mode == "unweighted_nonzero_tv":
        variants["global_split"]["tv_bound"] = 0.05
        variants["global_split"]["structure"]["tv_bound"] = 0.05
    elif tamper_mode == "tv_structure_mismatch":
        variants["ss_wcp_full"]["tv_bound"] = 0.25
    elif tamper_mode == "missing_coverage":
        del variants["ss_wcp_full"]["coverage"]
    elif tamper_mode == "nan_tv":
        variants["ss_wcp_full"]["tv_bound"] = float("nan")
        variants["ss_wcp_full"]["structure"]["tv_bound"] = float("nan")
    elif tamper_mode == "inf_alpha":
        variants["ss_wcp_full"]["structure"]["alpha"] = float("inf")

    res = audit_mod.audit_barber_tv_diagnostic(s)
    assert res["checks_ok"] is False
    assert len(res["violations"]) >= 1


# ---------------------------------------------------------------------------
# 9. Nonfinite guards on existing checks & end-to-end strict CLI failure
# ---------------------------------------------------------------------------

def test_existing_checks_guard_against_nonfinite_and_missing_inputs(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    s_aurc = copy.deepcopy(archived_summary)
    s_aurc["runs"]["mbert_large_clean_fit_s42"]["h3_conformal"]["h3b_shift_coverage"]["rate_100pct"]["variants"]["ss_wcp_full"]["aurc"] = float("nan")
    res_aurc = audit_mod.audit_aurc_attribution(s_aurc)
    assert res_aurc["checks_ok"] is False
    assert len(res_aurc["violations"]) >= 1

    s_h4 = copy.deepcopy(archived_summary)
    s_h4["h4_velocity"]["pilot_auroc"] = float("inf")
    res_h4 = audit_mod.audit_h4_direction(s_h4)
    assert res_h4["checks_ok"] is False
    assert len(res_h4["violations"]) >= 1

    s_decomp = copy.deepcopy(archived_summary)
    del s_decomp["runs"]["mbert_large_clean_fit_s42"]["h3_conformal"]["h3b_shift_coverage"]["rate_100pct"]["variants"]["global_split"]["abstain_rate"]
    res_decomp = audit_mod.audit_binary_set_decomposition(s_decomp)
    assert res_decomp["checks_ok"] is False
    assert len(res_decomp["invalid_cells"]) == 1


def test_strict_cli_fails_cleanly_on_tampered_summary_json_and_text(
    audit_mod, archived_summary: Dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tampered = copy.deepcopy(archived_summary)
    tampered["runs"]["mbert_large_clean_fit_s42"]["tau_cal_1pct"]["tau"] = 0.99
    tampered_path = tmp_path / "summary_tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

    rc_json = audit_mod.main(
        ["--summary", str(tampered_path), "--manifest", str(MANIFEST_PATH), "--pred-dir", str(PRED_DIR), "--format", "json", "--strict"]
    )
    assert rc_json == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_checks_ok"] is False
    assert payload["p_for_h3_threshold_mismatch"]["checks_ok"] is False

    rc_text = audit_mod.main(
        ["--summary", str(tampered_path), "--manifest", str(MANIFEST_PATH), "--pred-dir", str(PRED_DIR), "--format", "text", "--strict"]
    )
    assert rc_text == 1
    out_text = capsys.readouterr().out
    assert "all_checks_ok : False" in out_text


def test_archive_audit_doc_numbers_match_live_audit_for_three_new_issues(
    audit_mod, archived_summary: Dict[str, Any]
) -> None:
    text = AUDIT_DOC.read_text(encoding="utf-8")
    tm = audit_mod.audit_p_for_h3_threshold_mismatch(archived_summary)
    lm = audit_mod.audit_length_mcp_variant(archived_summary)
    tv = audit_mod.audit_barber_tv_diagnostic(archived_summary)

    # Issue 1 illustrative table rows
    for rid in (
        "mbert_large_clean_fit_s42",
        "deberta_large_clean_fit_s42",
        "deberta_large_clean_fit_s1337",
        "kev_fitted_clean_fit_s2026",
        "ext_desklib",
        "zs_surprisal",
    ):
        rec = tm["per_run"][rid]
        row = (
            f"| `{rid}` | {rec['tau_tscale_1pct']:.6f} | {rec['tau_dqats_1pct']:.6f} "
            f"| {rec['tau_diff_dqats_minus_tscale']:+.6f} | {rec['dp_dqats_aurc']:.6f} "
            f"| {rec['h3b_100_global_split_aurc']:.6f} | {rec['dp_dqats_minus_h3b_100_global_aurc']:+.6f} |"
        )
        assert row in text, f"Missing or mismatched Issue 1 row for {rid}: {row}"

    # Issue 2 primary H3a table rows
    for vn in ("global_split", "ss_mcp_h3a", "length_mcp_2505_05084", "ps_wcp_h3b", "ss_wcp_full"):
        rec = lm["primary_h3a_comparison"][vn]
        row = (
            f"| `{vn}` | `{rec['sswcp_variant']}` | {rec['n_strata']} "
            f"| {rec['worst_esl_fpr']:.6f} | `{rec['worst_esl_group']}` "
            f"| {rec['esl_abstain_rate']:.6f} | {rec['esl_unbounded_frac']:.6f} "
            f"| {rec['neg_ctrl_fpr']:.6f} | {rec['neg_ctrl_abstain_rate']:.6f} "
            f"| {rec['clean_ai_tpr']:.6f} |"
        )
        assert row in text, f"Missing or mismatched Issue 2 row for {vn}: {row}"

    # Issue 3 barber_tv_bound summary table rows
    for vn, label in (
        ("global_split", "Unweighted"),
        ("length_mcp_2505_05084", "Unweighted"),
        ("ss_mcp_h3a", "Unweighted"),
        ("ps_wcp_h3b", "Weighted"),
        ("ss_wcp_full", "Weighted"),
    ):
        rec = tv["by_variant"][vn]
        row = (
            f"| `{vn}` | {label} | {rec['total_cells']} | {rec['positive_shortfall_cells']} "
            f"| {rec['exceed_cells']} | {rec['tv_bound_min']:.6f} to {rec['tv_bound_max']:.6f} "
            f"| {rec['max_shortfall_minus_tv']:+.6f} |"
        )
        assert row in text, f"Missing or mismatched Issue 3 row for {vn}: {row}"

    all_max = max(v["max_shortfall_minus_tv"] for v in tv["by_variant"].values())
    unw_max = max(v["max_shortfall_minus_tv"] for v in tv["by_variant"].values() if not v["use_density_weights"])
    w_max = max(v["max_shortfall_minus_tv"] for v in tv["by_variant"].values() if v["use_density_weights"])
    assert f"| All H3b cells | Mixed | {tv['total_cells']} | {tv['positive_shortfall_all_cells']} | {tv['exceed_all_cells']} | 0.000000 to 0.642022 | {all_max:+.6f} |" in text
    assert f"| Weighted cells (`ps_wcp_h3b`, `ss_wcp_full`) | Weighted | {tv['weighted_cells']} | {tv['positive_shortfall_weighted_cells']} | {tv['exceed_weighted_cells']} | 0.071202 to 0.642022 | {w_max:+.6f} |" in text
    assert f"| Unweighted cells (3 variants below) | Unweighted | {tv['unweighted_cells']} | {tv['positive_shortfall_unweighted_cells']} | {tv['exceed_unweighted_cells']} | 0.000000 to 0.000000 | {unw_max:+.6f} |" in text
