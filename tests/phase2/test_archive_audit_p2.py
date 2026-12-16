"""Focused lightweight tests for the read-only PARSEC Phase 2 archive audit."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from parsec.report_p2 import validate_gfm_markdown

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
