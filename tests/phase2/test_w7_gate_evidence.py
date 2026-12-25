"""Focused regression tests for W7 gate evidence (P2-F4 and P2-F7) and archived recomputation."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
W7_SCRIPT = REPO_ROOT / "experiments" / "phase2" / "w7_run_analysis.py"


def _load_w7_module():
    spec = importlib.util.spec_from_file_location("w7_run_analysis_gate_test_mod", W7_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_clean_src_parsec(root: Path, extra_file: Optional[tuple[str, str]] = None) -> None:
    src = root / "src" / "parsec"
    src.mkdir(parents=True, exist_ok=True)
    (src / "__init__.py").write_text('"""Minimal pure-NumPy package."""\nimport numpy as np\n', encoding="utf-8")
    (src / "metrics.py").write_text("import math\nimport numpy as np\n", encoding="utf-8")
    if extra_file is not None:
        fname, content = extra_file
        (src / fname).write_text(content, encoding="utf-8")


def _make_fake_git_runner(
    *,
    in_worktree: bool = True,
    available_refs: tuple[str, ...] = ("origin/main",),
    branch_diff_stdout: str = "",
    branch_diff_rc: int = 0,
    head_diff_stdout: str = "",
    head_diff_rc: int = 0,
    status_stdout: str = "",
    status_rc: int = 0,
    unignored_dirs: tuple[str, ...] = (),
    check_ignore_rc_override: Optional[int] = None,
    ls_files: tuple[str, ...] = (),
    ls_files_rc: int = 0,
    raise_oserror: bool = False,
):
    def _runner(args, cwd):
        if raise_oserror:
            return None
        cmd = list(args)
        if cmd[:2] == ["rev-parse", "--is-inside-work-tree"]:
            return subprocess.CompletedProcess(
                cmd, 0 if in_worktree else 128, stdout="true\n" if in_worktree else "", stderr=""
            )
        if cmd[:3] == ["rev-parse", "--verify", "--quiet"]:
            ref = cmd[3]
            return subprocess.CompletedProcess(
                cmd, 0 if ref in available_refs else 128, stdout="deadbeef\n" if ref in available_refs else "", stderr=""
            )
        if cmd[:2] == ["diff", "--name-only"] and len(cmd) >= 3 and "..." in cmd[2]:
            return subprocess.CompletedProcess(cmd, branch_diff_rc, stdout=branch_diff_stdout, stderr="")
        if cmd[:3] == ["diff", "--name-only", "HEAD"]:
            return subprocess.CompletedProcess(cmd, head_diff_rc, stdout=head_diff_stdout, stderr="")
        if cmd[:2] == ["status", "--porcelain=v1"]:
            return subprocess.CompletedProcess(cmd, status_rc, stdout=status_stdout, stderr="")
        if cmd[:2] == ["check-ignore", "-q"]:
            if check_ignore_rc_override is not None:
                return subprocess.CompletedProcess(cmd, check_ignore_rc_override, stdout="", stderr="")
            probe = cmd[2]
            is_unignored = any(probe.startswith(d + "/") for d in unignored_dirs)
            return subprocess.CompletedProcess(cmd, 1 if is_unignored else 0, stdout="", stderr="")
        if cmd[:1] == ["ls-files"]:
            payload = "\0".join(ls_files) + ("\0" if ls_files else "")
            return subprocess.CompletedProcess(cmd, ls_files_rc, stdout=payload, stderr="")
        raise AssertionError(f"unexpected git command in test double: {cmd}")

    return _runner


def _make_h3a_variant(
    *,
    worst_esl_fpr: float,
    ref_fpr: Optional[float],
    ref_gap: Optional[float] = None,
    max_min_gap: Optional[float] = None,
    clean_ai_tpr: float = 0.98,
    clean_ai_abstain_rate: float = 0.01,
    neg_ctrl_abstain_rate: float = 0.05,
    neg_ctrl_fpr: float = 0.01,
) -> Dict[str, Any]:
    disp: Dict[str, Any] = {}
    if ref_fpr is not None:
        disp["ref_group"] = "persuade_native"
        disp["ref_fpr"] = ref_fpr
        disp["ref_gap"] = (
            float(max(0.0, worst_esl_fpr - ref_fpr)) if ref_gap is None else ref_gap
        )
    disp["max_min_gap"] = (
        float(abs(worst_esl_fpr - (ref_fpr if ref_fpr is not None else 0.0)))
        if max_min_gap is None
        else max_min_gap
    )
    return {
        "worst_esl_fpr": worst_esl_fpr,
        "esl_disparity": disp,
        "clean_ai_tpr": clean_ai_tpr,
        "clean_ai_abstain_rate": clean_ai_abstain_rate,
        "neg_ctrl_abstain_rate": neg_ctrl_abstain_rate,
        "neg_ctrl_fpr": neg_ctrl_fpr,
    }


def _make_primary_run_with_h3a(
    *,
    global_var: Dict[str, Any],
    length_var: Dict[str, Any],
    ss_var: Dict[str, Any],
    p_two_sided: float = 0.001,
    p_vs_length: Optional[float] = None,
    typo_extra_fn: float = 0.0,
    run_id: str = "mbert_large_clean_fit_s42",
) -> Dict[str, Any]:
    h3a: Dict[str, Any] = {
        "variants": {
            "global_split": global_var,
            "length_mcp_2505_05084": length_var,
            "ss_mcp_h3a": ss_var,
        },
        "paired_diff_ss_mcp_minus_global_esl_fpr": {"p_two_sided": p_two_sided},
        "typo_extra_fn": typo_extra_fn,
    }
    if p_vs_length is not None:
        h3a["paired_diff_ss_mcp_minus_length_mcp_esl_fpr"] = {"p_two_sided": p_vs_length}
    return {
        "run_id": run_id,
        "barred_from_raid_ood_claims": False,
        "meta": {"model_key": "mbert_large", "regime": "clean_fit", "seed": 42},
        "h3_conformal": {"h3a_esl_fairness": h3a},
    }


# ---------------------------------------------------------------------------
# P2-F7 Engineering Gate fail-closed regression tests
# ---------------------------------------------------------------------------


def test_engineering_gate_fails_closed_when_pytest_unverified_and_passes_when_verified(
    tmp_path: Path, monkeypatch
):
    w7 = _load_w7_module()
    _make_clean_src_parsec(tmp_path)
    p2_file = tmp_path / "results" / "phase2" / "summary_p2.json"
    p2_file.parent.mkdir(parents=True, exist_ok=True)
    p2_file.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(
        w7,
        "_run_git_readonly",
        _make_fake_git_runner(ls_files=("results/phase2/summary_p2.json",)),
    )

    # Default (no pytest_returncode): pytest_passed MUST fail closed
    unverified = w7.check_engineering_gate(repo_root=tmp_path)
    assert unverified["pure_numpy_core"] is True
    assert unverified["phase1_frozen_clean"] is True
    assert unverified["storage_hygiene_ok"] is True
    assert unverified["pytest_verified"] is False
    assert unverified["pytest_passed"] is False
    assert unverified["pytest_status"] == "unverified"

    gates_fail, _, _ = w7.build_gates_and_holm({}, {}, repo_root=tmp_path)
    assert gates_fail["P2-F7"]["status"] == "fail"

    # bool or non-zero exit codes must fail closed
    for bad_rc in (True, False, 1, 2, "0"):
        res_bad = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=bad_rc)  # type: ignore[arg-type]
        assert res_bad["pytest_passed"] is False, f"expected fail-closed for pytest_returncode={bad_rc!r}"

    # Explicit integer exit code 0 passes when all other checks also pass
    verified = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=0)
    assert verified["pytest_verified"] is True
    assert verified["pytest_passed"] is True
    assert verified["pytest_returncode"] == 0
    assert verified["pytest_status"] == "passed"

    gates_pass, _, _ = w7.build_gates_and_holm({}, {}, repo_root=tmp_path, pytest_returncode=0)
    assert gates_pass["P2-F7"]["status"] == "pass"


@pytest.mark.parametrize(
    "git_kwargs,expected_dirty",
    [
        ({"raise_oserror": True}, []),
        ({"in_worktree": False}, []),
        ({"available_refs": ()}, []),
        ({"branch_diff_rc": 128}, []),
        ({"head_diff_rc": 128}, []),
        ({"status_rc": 128}, []),
        ({"branch_diff_stdout": "docs/RESULTS.md\n"}, ["docs/RESULTS.md"]),
        ({"head_diff_stdout": "src/parsec/metrics.py\n"}, ["src/parsec/metrics.py"]),
        ({"status_stdout": "?? results/predictions/new_leak.npz\n"}, ["results/predictions/new_leak.npz"]),
    ],
)
def test_engineering_gate_phase1_fails_closed_on_unverifiable_or_dirty(
    tmp_path: Path, monkeypatch, git_kwargs: Dict[str, Any], expected_dirty: List[str]
):
    w7 = _load_w7_module()
    _make_clean_src_parsec(tmp_path)
    monkeypatch.setattr(w7, "_run_git_readonly", _make_fake_git_runner(**git_kwargs))

    ev = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=0)
    assert ev["phase1_frozen_clean"] is False
    assert ev["dirty_frozen_files"] == expected_dirty
    gates, _, _ = w7.build_gates_and_holm({}, {}, repo_root=tmp_path, pytest_returncode=0)
    assert gates["P2-F7"]["status"] == "fail"


def test_engineering_gate_pure_numpy_fails_closed_when_missing_empty_or_forbidden(
    tmp_path: Path, monkeypatch
):
    w7 = _load_w7_module()
    monkeypatch.setattr(w7, "_run_git_readonly", _make_fake_git_runner())

    # Missing src/parsec/ -> must fail closed (not True)
    ev_missing = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=0)
    assert ev_missing["pure_numpy_core"] is False
    assert "unverifiable" in ev_missing["pure_numpy_core_status"]

    # Empty src/parsec/ -> must fail closed
    (tmp_path / "src" / "parsec").mkdir(parents=True)
    ev_empty = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=0)
    assert ev_empty["pure_numpy_core"] is False

    # Forbidden import (matplotlib inside report_p2.py) -> must fail closed
    _make_clean_src_parsec(tmp_path, extra_file=("report_p2.py", "import matplotlib\n"))
    ev_bad = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=0)
    assert ev_bad["pure_numpy_core"] is False
    assert any("matplotlib" in v for v in ev_bad["forbidden_import_violations"])


def test_engineering_gate_storage_hygiene_fails_closed_on_size_ignore_forbidden_or_error(
    tmp_path: Path, monkeypatch
):
    w7 = _load_w7_module()
    _make_clean_src_parsec(tmp_path)
    f_ok = tmp_path / "results" / "phase2" / "summary_p2.json"
    f_ok.parent.mkdir(parents=True, exist_ok=True)
    f_ok.write_bytes(b"x" * 1024)

    # 1. Exact limit (1024 >= 1024) fails strictly (< limit required)
    monkeypatch.setattr(
        w7,
        "_run_git_readonly",
        _make_fake_git_runner(ls_files=("results/phase2/summary_p2.json",)),
    )
    ev_over = w7.check_engineering_gate(
        repo_root=tmp_path, pytest_returncode=0, storage_limit_bytes=1024
    )
    assert ev_over["storage_hygiene_ok"] is False
    assert ev_over["tracked_results_phase2_bytes"] == 1024
    assert "exceeds_storage_limit" in ev_over["storage_hygiene_status"]

    # Strictly below limit (1024 < 1025) passes
    ev_under = w7.check_engineering_gate(
        repo_root=tmp_path, pytest_returncode=0, storage_limit_bytes=1025
    )
    assert ev_under["storage_hygiene_ok"] is True

    # 2. Unignored required heavy directory fails
    monkeypatch.setattr(
        w7,
        "_run_git_readonly",
        _make_fake_git_runner(
            unignored_dirs=("results/phase2/embeddings",),
            ls_files=("results/phase2/summary_p2.json",),
        ),
    )
    ev_unig = w7.check_engineering_gate(
        repo_root=tmp_path, pytest_returncode=0, storage_limit_bytes=4096
    )
    assert ev_unig["storage_hygiene_ok"] is False
    assert ev_unig["unignored_required_dirs"] == ["results/phase2/embeddings"]

    # 3. Tracked forbidden weight file fails even if tiny
    f_wt = tmp_path / "results" / "phase2" / "model.safetensors"
    f_wt.write_bytes(b"abc")
    monkeypatch.setattr(
        w7,
        "_run_git_readonly",
        _make_fake_git_runner(ls_files=("results/phase2/model.safetensors",)),
    )
    ev_wt = w7.check_engineering_gate(
        repo_root=tmp_path, pytest_returncode=0, storage_limit_bytes=4096
    )
    assert ev_wt["storage_hygiene_ok"] is False
    assert ev_wt["tracked_forbidden_storage_files"] == ["results/phase2/model.safetensors"]

    # 4. git ls-files failure or missing file on disk fails closed
    monkeypatch.setattr(
        w7,
        "_run_git_readonly",
        _make_fake_git_runner(ls_files_rc=128),
    )
    ev_ls_err = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=0)
    assert ev_ls_err["storage_hygiene_ok"] is False

    monkeypatch.setattr(
        w7,
        "_run_git_readonly",
        _make_fake_git_runner(ls_files=("results/phase2/missing.npz",)),
    )
    ev_missing_file = w7.check_engineering_gate(repo_root=tmp_path, pytest_returncode=0)
    assert ev_missing_file["storage_hygiene_ok"] is False


# ---------------------------------------------------------------------------
# P2-F4 beats_length_mcp & unclipped gap regression tests
# ---------------------------------------------------------------------------


def test_p2_f4_archived_clipped_gap_collapse_does_not_beat_length_mcp():
    """Reproduce archived mbert_large_clean_fit_s42: ref_gap=0 collapse must NOT beat Length-MCP."""
    w7 = _load_w7_module()
    g_var = _make_h3a_variant(
        worst_esl_fpr=0.9477013267510028,
        ref_fpr=0.9655,
        ref_gap=0.0,
        max_min_gap=0.4255,
        neg_ctrl_fpr=0.7847362062021748,
        neg_ctrl_abstain_rate=0.0004027386226339106,
        clean_ai_tpr=0.9895,
    )
    l_var = _make_h3a_variant(
        worst_esl_fpr=0.7103896103896103,
        ref_fpr=0.438,
        ref_gap=0.27238961038961035,
        max_min_gap=0.4903896103896104,
        neg_ctrl_fpr=0.35662505034232783,
        neg_ctrl_abstain_rate=0.44603302456705596,
        clean_ai_tpr=0.8995,
    )
    s_var = copy.deepcopy(g_var)
    run = _make_primary_run_with_h3a(
        global_var=g_var, length_var=l_var, ss_var=s_var, p_two_sided=1.0
    )

    f4_in, pv = w7.compute_p2_f4_gate_input(run)
    assert f4_in is not None
    assert pv == pytest.approx(1.0)
    assert f4_in["beats_length_mcp"] is False
    assert f4_in["rel_gap_reduction"] == pytest.approx(0.0)
    assert f4_in["ss_mcp_esl_vs_native_gap_signed"] == pytest.approx(0.9477013267510028 - 0.9655)
    assert f4_in["ss_mcp_esl_vs_native_gap_abs"] == pytest.approx(abs(0.9477013267510028 - 0.9655))
    assert f4_in["length_mcp_esl_vs_native_gap_abs"] == pytest.approx(0.7103896103896103 - 0.438)


@pytest.mark.parametrize(
    "ss_esl,ss_ref,len_esl,len_ref,expected_beats",
    [
        # Exact tie on positive gap & worst ESL -> must NOT beat
        (0.050, 0.010, 0.050, 0.010, False),
        # Exact tie at clipped-zero gap -> must NOT beat
        (0.008, 0.010, 0.008, 0.010, False),
        # Leveling-down (deberta s1337 pattern): smaller gap ONLY via worse ESL & worse native -> False
        (0.1688, 0.1192, 0.1247, 0.0435, False),
        # Native inflation below ESL: lower ESL by 0.001 but blown-up native FPR -> larger abs_gap -> False
        (0.007, 0.050, 0.008, 0.010, False),
        # Tied worst_esl_fpr even with smaller gap -> strict improvement required -> False
        (0.050, 0.040, 0.050, 0.010, False),
        # Genuine strict win with positive gaps -> True
        (0.018, 0.010, 0.060, 0.010, True),
        # Genuine strict win where SS-MCP eliminates excess ESL gap cleanly -> True
        (0.008, 0.010, 0.060, 0.010, True),
        # Genuine strict win where both are slightly below native -> True
        (0.009, 0.010, 0.015, 0.020, True),
    ],
)
def test_p2_f4_beats_length_mcp_strict_unclipped_semantics(
    ss_esl: float, ss_ref: float, len_esl: float, len_ref: float, expected_beats: bool
):
    w7 = _load_w7_module()
    g_var = _make_h3a_variant(worst_esl_fpr=0.20, ref_fpr=0.01)
    l_var = _make_h3a_variant(worst_esl_fpr=len_esl, ref_fpr=len_ref)
    s_var = _make_h3a_variant(worst_esl_fpr=ss_esl, ref_fpr=ss_ref)
    run = _make_primary_run_with_h3a(global_var=g_var, length_var=l_var, ss_var=s_var)

    f4_in, _ = w7.compute_p2_f4_gate_input(run)
    assert f4_in is not None
    assert f4_in["beats_length_mcp"] is expected_beats


def test_p2_f4_fails_closed_on_non_finite_gap_or_missing_reference():
    w7 = _load_w7_module()
    g_var = _make_h3a_variant(worst_esl_fpr=0.20, ref_fpr=None, max_min_gap=0.18)
    l_var = _make_h3a_variant(worst_esl_fpr=0.06, ref_fpr=None, max_min_gap=0.05)
    s_var = _make_h3a_variant(worst_esl_fpr=0.02, ref_fpr=None, max_min_gap=0.01)
    run = _make_primary_run_with_h3a(global_var=g_var, length_var=l_var, ss_var=s_var)

    f4_in, _ = w7.compute_p2_f4_gate_input(run)
    assert f4_in is not None
    assert f4_in["beats_length_mcp"] is False
    assert f4_in["ss_mcp_esl_vs_native_gap_signed"] is None

    # Non-finite worst_esl_fpr -> fail closed
    s_nan = _make_h3a_variant(worst_esl_fpr=float("nan"), ref_fpr=0.01, max_min_gap=float("nan"))
    run_nan = _make_primary_run_with_h3a(global_var=g_var, length_var=l_var, ss_var=s_nan)
    f4_nan, _ = w7.compute_p2_f4_gate_input(run_nan)
    assert f4_nan is not None
    assert f4_nan["beats_length_mcp"] is False


def test_p2_f4_p_comparator_distinguishes_length_mcp_vs_global_split_contrast():
    """Verify P2-F4 passes only when paired p-value compares against length_mcp_2505_05084."""
    w7 = _load_w7_module()
    g_var = _make_h3a_variant(worst_esl_fpr=0.20, ref_fpr=0.01)
    l_var = _make_h3a_variant(worst_esl_fpr=0.06, ref_fpr=0.01)
    s_var = _make_h3a_variant(worst_esl_fpr=0.018, ref_fpr=0.01)

    # Archived-style run with only global_split contrast -> p_comparator='global_split', fails closed in gate
    run_global_only = _make_primary_run_with_h3a(
        global_var=g_var, length_var=l_var, ss_var=s_var, p_two_sided=0.001
    )
    gates_g, _, gi_g = w7.build_gates_and_holm({"mbert_large_clean_fit_s42": run_global_only}, {})
    assert gi_g["P2-F4"]["beats_length_mcp"] is True
    assert gi_g["P2-F4"]["p_comparator"] == "global_split"
    assert gates_g["P2-F4"]["status"] == "fail"

    # Full run with paired Length-MCP contrast -> p_comparator='length_mcp_2505_05084', passes gate
    run_with_len = _make_primary_run_with_h3a(
        global_var=g_var, length_var=l_var, ss_var=s_var, p_two_sided=0.001, p_vs_length=0.002
    )
    gates_l, _, gi_l = w7.build_gates_and_holm({"mbert_large_clean_fit_s42": run_with_len}, {})
    assert gi_l["P2-F4"]["beats_length_mcp"] is True
    assert gi_l["P2-F4"]["p_comparator"] == "length_mcp_2505_05084"
    assert gates_l["P2-F4"]["p_raw"] == pytest.approx(0.002)
    assert gates_l["P2-F4"]["status"] == "pass"


# ---------------------------------------------------------------------------
# Independent recomputation from archived summary (read-only)
# ---------------------------------------------------------------------------


def test_recompute_affected_gate_verdicts_synthetic_readonly(tmp_path: Path, monkeypatch):
    w7 = _load_w7_module()
    _make_clean_src_parsec(tmp_path)
    p2_out = tmp_path / "results" / "phase2"
    p2_out.mkdir(parents=True)
    monkeypatch.setattr(
        w7,
        "_run_git_readonly",
        _make_fake_git_runner(ls_files=("results/phase2/summary_p2.json",)),
    )

    archived_summary = {
        "config": {"alpha_fwer": 0.05},
        "runs": {
            "mbert_large_clean_fit_s42": _make_primary_run_with_h3a(
                global_var=_make_h3a_variant(worst_esl_fpr=0.95, ref_fpr=0.97, ref_gap=0.0),
                length_var=_make_h3a_variant(worst_esl_fpr=0.71, ref_fpr=0.44, ref_gap=0.27),
                ss_var=_make_h3a_variant(
                    worst_esl_fpr=0.95,
                    ref_fpr=0.97,
                    ref_gap=0.0,
                    neg_ctrl_fpr=0.78,
                    neg_ctrl_abstain_rate=0.001,
                ),
                p_two_sided=1.0,
            )
        },
        "gates": {
            "P2-F4": {"status": "kill", "evidence": {"primary_run": "mbert_large_clean_fit_s42", "beats_length_mcp": True}},
            "P2-F7": {"status": "pass", "evidence": {"pytest_passed": True, "storage_hygiene_ok": True}},
        },
        "holm_bonferroni": {
            "gate_family": {
                "alpha": 0.05,
                "raw_p": {"P2-F1": 0.001, "P2-F3": 0.001, "P2-F4": 1.0, "P2-F5": 0.001, "P2-F6": 0.001},
            }
        },
    }
    summary_path = p2_out / "summary_p2.json"
    summary_path.write_text(json.dumps(archived_summary, sort_keys=True) + "\n", encoding="utf-8")
    before_sha = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    before_dict = copy.deepcopy(archived_summary)

    recomp_path = w7.recompute_affected_gate_verdicts(summary_path, repo_root=tmp_path)
    recomp_dict = w7.recompute_affected_gate_verdicts(archived_summary, repo_root=tmp_path)

    assert recomp_path == recomp_dict
    assert hashlib.sha256(summary_path.read_bytes()).hexdigest() == before_sha
    assert archived_summary == before_dict
    json.dumps(recomp_path, allow_nan=False)

    assert recomp_path["affected_gates"] == ["P2-F4", "P2-F7"]
    assert recomp_path["gates"]["P2-F4"]["status"] == "kill"
    assert recomp_path["gates"]["P2-F4"]["evidence"]["beats_length_mcp"] is False
    assert recomp_path["gates"]["P2-F4"]["p_holm"] == pytest.approx(1.0)
    assert recomp_path["gates"]["P2-F7"]["status"] == "fail"
    assert recomp_path["gates"]["P2-F7"]["evidence"]["pytest_passed"] is False
    assert recomp_path["gates"]["P2-F7"]["evidence"]["storage_hygiene_ok"] is True


def test_recompute_affected_gate_verdicts_on_archived_repo_summary_readonly():
    """Verify read-only recomputation on the real archived summary_p2.json (never modifies disk)."""
    summary_path = REPO_ROOT / "results" / "phase2" / "summary_p2.json"
    if not summary_path.is_file():
        pytest.skip("archived results/phase2/summary_p2.json not present")

    w7 = _load_w7_module()
    before_sha = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    out = w7.recompute_affected_gate_verdicts(summary_path, repo_root=REPO_ROOT)

    assert hashlib.sha256(summary_path.read_bytes()).hexdigest() == before_sha
    json.dumps(out, allow_nan=False)

    # P2-F4: beats_length_mcp repaired from erroneous True -> False; status remains kill
    f4 = out["gates"]["P2-F4"]
    assert f4["status"] == "kill"
    assert f4["evidence"]["primary_run"] == "mbert_large_clean_fit_s42"
    assert f4["evidence"]["beats_length_mcp"] is False
    assert f4["evidence"]["p_comparator"] == "global_split"
    assert f4["evidence"]["rel_gap_reduction"] == pytest.approx(0.0)
    assert f4["p_holm"] == pytest.approx(1.0)

    # P2-F7: archived failure remains separate from current storage and unverified pytest
    f7 = out["gates"]["P2-F7"]
    assert f7["status"] == "fail"
    assert f7["evidence"]["pure_numpy_core"] is True
    assert f7["evidence"]["phase1_frozen_clean"] is True
    assert f7["evidence"]["pytest_passed"] is False
    assert f7["evidence"]["pytest_status"] == "unverified"
    archived = json.loads(summary_path.read_bytes())["gates"]["P2-F7"]
    assert archived["status"] == "fail"
    assert archived["evidence"]["tracked_results_phase2_bytes"] > w7.PHASE2_STORAGE_LIMIT_BYTES
    assert f7["evidence"]["storage_hygiene_ok"] is True
    assert 0 < f7["evidence"]["tracked_results_phase2_bytes"] < w7.PHASE2_STORAGE_LIMIT_BYTES
