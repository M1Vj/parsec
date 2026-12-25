"""Comprehensive cross-stage W3-W6 -> W7 data contract, math, and sharded H4 tests.

Strictly ZERO local ML execution, model inference, HF downloads, or torch/vllm
execution: pure NumPy + stdlib + pytest with synthetic fixtures only.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

from parsec import metrics as p_met
from parsec import report_p2 as p_report2

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE2_DIR = REPO_ROOT / "experiments" / "phase2"

W3_SCRIPT = PHASE2_DIR / "w3_train_encoders.py"
W4_SCRIPT = PHASE2_DIR / "w4_train_kev.py"
W5_SCRIPT = PHASE2_DIR / "w5_zeroshot_refs.py"
W6_SCRIPT = PHASE2_DIR / "w6_h4_velocity.py"
W7_SCRIPT = PHASE2_DIR / "w7_run_analysis.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_saved_npz_keys(script_path: Path, func_name: str) -> set[str]:
    """Statically extract keyword keys passed to ``np.savez_compressed`` or dict payload in ``func_name``."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr == "savez_compressed":
                        for kw in sub.keywords:
                            if kw.arg is not None:
                                keys.add(kw.arg)
                if isinstance(sub, ast.Dict):
                    for k_node in sub.keys:
                        if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                            keys.add(k_node.value)
    return keys


# ---------------------------------------------------------------------------
# 1. Zero-ML import safety & cross-stage schema contract checks
# ---------------------------------------------------------------------------

def test_w3_w6_modules_import_without_torch_or_vllm():
    """Importing W3-W6 helper modules must never pull torch, transformers, peft, or vllm."""
    forbidden = ("torch", "transformers", "peft", "vllm", "datasets")
    pre_loaded = {m for m in forbidden if m in sys.modules}
    w3 = _load_module("parsec_test_w3", W3_SCRIPT)
    w4 = _load_module("parsec_test_w4", W4_SCRIPT)
    w5 = _load_module("parsec_test_w5", W5_SCRIPT)
    w6 = _load_module("parsec_test_w6", W6_SCRIPT)
    post_loaded = {m for m in forbidden if m in sys.modules}
    assert post_loaded - pre_loaded == set(), f"Unexpected ML imports: {post_loaded - pre_loaded}"
    assert w3.STYLE_COLS == w4.STYLE_COLS == w5.STYLE_COLS
    assert len(w3.STYLE_COLS) == 10


def test_cross_stage_npz_keys_and_split_names_match_w7():
    """Every array key and split name required by W7 must be emitted by W3/W4/W5/W6."""
    required_backbone_keys = {
        "doc_ids",
        "source_ids",
        "split_names",
        "domains",
        "attacks",
        "models",
        "is_ood_generator",
        "dose_k",
        "paraphraser",
        "esl_group",
        "edited",
        "y_true",
        "logits",
        "style_features",
        "metadata_json",
    }

    w3_keys = _parse_saved_npz_keys(W3_SCRIPT, "eval_encoder")
    w4_keys = _parse_saved_npz_keys(W4_SCRIPT, "eval_kev")
    w5_keys = _parse_saved_npz_keys(W5_SCRIPT, "_save_standard_npz")
    w5_zs_keys = _parse_saved_npz_keys(W5_SCRIPT, "run_zs_surprisal")
    w6_keys = _parse_saved_npz_keys(W6_SCRIPT, "run_full") | _parse_saved_npz_keys(
        W6_SCRIPT, "compute_velocity_bundle"
    )

    assert required_backbone_keys | {"pca32"} <= w3_keys
    assert required_backbone_keys | {"pca32"} <= w4_keys
    assert required_backbone_keys <= w5_keys
    assert {"diveye_features", "binoculars_score"} <= w5_zs_keys

    required_h4_keys = {
        "doc_ids",
        "source_ids",
        "vel_splits",
        "vel_strata",
        "y_true",
        "is_esl",
        "base_logit",
        "mean_para_logit",
        "logit_velocity",
        "signed_velocity",
        "traj_variance",
        "ppl_orig",
        "mean_ppl_para",
        "delta_ppl",
        "metadata_json",
    }
    assert required_h4_keys <= w6_keys

    # All 8 canonical split names emitted in W3/W4/W5 eval loaders must match W7 expectations
    canonical_splits = (
        "calib_fit",
        "calib_conf",
        "eval",
        "eval_unicode_norm",
        "esl",
        "mage",
        "calib_traj",
        "eval_traj",
    )
    for script in (W3_SCRIPT, W4_SCRIPT, W5_SCRIPT, W7_SCRIPT):
        src = script.read_text(encoding="utf-8")
        for sp in canonical_splits:
            assert f'"{sp}"' in src, f"Split name {sp!r} missing from {script.name}"


# ---------------------------------------------------------------------------
# 2. W3/W4 Streaming calib_fit-first PCA-32 equivalence & Unicode NFKC policy
# ---------------------------------------------------------------------------

def test_w3_w4_streaming_calib_fit_pca32_matches_full_matrix_within_1e5():
    """Streaming calib_fit-first batched PCA-32 must match full-matrix PCA-32 within 1e-5."""
    w3 = _load_module("parsec_test_w3_pca", W3_SCRIPT)
    w4 = _load_module("parsec_test_w4_pca", W4_SCRIPT)

    rng = np.random.default_rng(20261204)
    n_calib, n_rest, dim = 96, 160, 128
    n_total = n_calib + n_rest

    # Realistic anisotropic embeddings with shuffled split placement
    scales = np.geomspace(4.0, 0.05, num=dim).astype(np.float32)
    embs_all = (rng.normal(0.0, 1.0, size=(n_total, dim)) * scales).astype(np.float32)
    perm = rng.permutation(n_total)
    calib_mask = np.zeros(n_total, dtype=bool)
    calib_mask[perm[:n_calib]] = True
    lengths = rng.integers(50, 1200, size=n_total, dtype=np.int32)

    # Full-matrix reference PCA-32 strictly fit on calib_fit rows
    x_calib_full = embs_all[calib_mask].astype(np.float64)
    ref_mean = x_calib_full.mean(axis=0, keepdims=True)
    _, _, ref_vt = np.linalg.svd(x_calib_full - ref_mean, full_matrices=False)
    ref_comp = ref_vt[:32].T
    ref_proj = ((embs_all.astype(np.float64) - ref_mean) @ ref_comp).astype(np.float32)

    for mod in (w3, w4):
        # Exact streaming order used by W3 eval_encoder & W4 eval_kev
        calib_indices = np.flatnonzero(calib_mask)
        rest_indices = np.flatnonzero(~calib_mask)
        calib_order = calib_indices[np.argsort(lengths[calib_indices], kind="stable")]
        rest_order = rest_indices[np.argsort(lengths[rest_indices], kind="stable")]

        bs = 17  # intentionally non-dividing batch size
        calib_buf = np.zeros((len(calib_order), dim), dtype=np.float32)
        for pos in range(0, len(calib_order), bs):
            b_idx = calib_order[pos : pos + bs]
            calib_buf[pos : pos + len(b_idx)] = embs_all[b_idx]

        pca_mean, pca_comp = mod.fit_pca_numpy(calib_buf, n_components=32)
        streamed = np.zeros((n_total, 32), dtype=np.float32)
        streamed[calib_order] = mod.apply_pca_numpy(calib_buf, pca_mean, pca_comp)
        for pos in range(0, len(rest_order), bs):
            b_idx = rest_order[pos : pos + bs]
            streamed[b_idx] = mod.apply_pca_numpy(embs_all[b_idx], pca_mean, pca_comp)

        assert streamed.shape == (n_total, 32)
        assert streamed.dtype == np.float32
        # Account for SVD sign ambiguity per principal axis (each eigenvector unique up to +/-1)
        signs = np.sign(np.sum(streamed * ref_proj, axis=0, keepdims=True))
        signs = np.where(signs == 0.0, 1.0, signs)
        aligned = streamed * signs
        max_abs_err = float(np.max(np.abs(aligned - ref_proj)))
        assert max_abs_err < 1e-5, f"{mod.__name__} streaming PCA max_abs_err={max_abs_err}"

        # Leakage check: drastically perturbing non-calib_fit embeddings cannot alter PCA basis
        embs_pert = embs_all.copy()
        embs_pert[~calib_mask] += 1000.0
        pca_mean_2, pca_comp_2 = mod.fit_pca_numpy(embs_pert[calib_order], n_components=32)
        assert np.array_equal(pca_mean, pca_mean_2)
        assert np.array_equal(pca_comp, pca_comp_2)

        # Zero-padding edge case when hidden dim < 32
        small_x = rng.normal(0.0, 1.0, size=(20, 12)).astype(np.float32)
        sm_m, sm_c = mod.fit_pca_numpy(small_x, n_components=32)
        sm_proj = mod.apply_pca_numpy(small_x, sm_m, sm_c)
        assert sm_proj.shape == (20, 32)
        assert sm_proj.dtype == np.float32
        assert np.all(sm_proj[:, 12:] == 0.0)


def test_w3_w4_w5_normalize_unicode_eval_nfkc_and_zero_width_strip():
    """Inference-only NFKC + zero-width strip behaves identically across W3/W4/W5."""
    w3 = _load_module("parsec_test_w3_uni", W3_SCRIPT)
    w4 = _load_module("parsec_test_w4_uni", W4_SCRIPT)
    w5 = _load_module("parsec_test_w5_uni", W5_SCRIPT)

    fns = [w3.normalize_unicode_eval, w4._normalize_unicode_eval, w5._normalize_unicode_eval]
    cases = [
        ("he\u200bl\u200cl\u200do\u200e\u200f\u2060\ufeff\u00ad", "hello"),
        ("\uff21\uff22\uff23 \ufb01le \ufb02ow", "ABC file flow"),
        ("x\u00b2 + y\u00b3 = \u00bd", "x2 + y3 = 1⁄2"),
        ("\U0001d400\U0001d401\U0001d402", "ABC"),
        ("plain ASCII 123!", "plain ASCII 123!"),
        ("", ""),
        (None, ""),
    ]
    for raw, expected in cases:
        for fn in fns:
            out = fn(raw)  # type: ignore[arg-type]
            assert out == expected
            assert fn(out) == out  # idempotent

    # Verify training functions in W3 and W4 NEVER invoke unicode normalization (P0-2)
    for script, train_fns in (
        (W3_SCRIPT, {"load_training_frame", "train_encoder"}),
        (W4_SCRIPT, {"_load_fit_df", "train_kev"}),
    ):
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in train_fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name):
                        assert "normalize_unicode" not in sub.id


# ---------------------------------------------------------------------------
# 3. W5 DivEye math, Binoculars direction, Desklib bar & RADAR label inversion
# ---------------------------------------------------------------------------

def test_w5_diveye_stats_from_surprisals_math_and_edge_cases():
    """Verify W5 DivEye 10-feature math, <3 token edge case, constant-std edge case & Binoculars ratio."""
    w5 = _load_module("parsec_test_w5_math", W5_SCRIPT)

    # 1. Exact analytical values on non-trivial sequence
    surp = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 2.0, 6.0, 1.0], dtype=np.float32)
    ent = np.array([2.5, 2.0, 3.0, 2.5, 3.5, 2.0, 4.0, 1.5], dtype=np.float32)
    xppl = np.array([2.0, 2.5, 4.5, 3.5, 5.5, 2.5, 6.5, 2.0], dtype=np.float32)
    feats, ratio = w5._diveye_stats_from_surprisals(surp, ent, xppl)

    assert feats.shape == (10,)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))
    assert np.isfinite(ratio)

    s64 = surp.astype(np.float64)
    mu = float(s64.mean())
    sd = float(s64.std(ddof=0))
    z = (s64 - mu) / sd
    exp_skew = float(np.mean(z**3))
    exp_kurt = float(np.mean(z**4) - 3.0)
    s0, s1 = s64[:-1] - mu, s64[1:] - mu
    exp_lag1 = float(np.sum(s0 * s1) / np.sqrt(np.sum(s0**2) * np.sum(s1**2)))
    exp_dmean = float(np.abs(np.diff(s64)).mean())
    exp_dstd = float(np.abs(np.diff(s64)).std(ddof=0))
    exp_esmooth = float(np.mean(np.abs(np.diff(ent.astype(np.float64)))))
    exp_xppl = float(xppl.astype(np.float64).mean())
    exp_ratio = mu / exp_xppl

    np.testing.assert_allclose(
        feats,
        np.array([mu, sd, exp_skew, exp_kurt, exp_lag1, exp_dmean, exp_dstd, exp_esmooth, mu, exp_xppl], dtype=np.float32),
        rtol=1e-5,
        atol=1e-6,
    )
    assert ratio == pytest.approx(exp_ratio, rel=1e-6)

    # 2. Short-doc (<3 tokens) edge cases: 0, 1, and 2 tokens
    for length in (0, 1, 2):
        s_short = np.full(length, 2.2, dtype=np.float32)
        e_short = np.full(length, 1.5, dtype=np.float32)
        x_short = np.full(length, 2.8, dtype=np.float32)
        f_sh, r_sh = w5._diveye_stats_from_surprisals(s_short, e_short, x_short)
        assert f_sh.shape == (10,) and f_sh.dtype == np.float32
        assert np.all(np.isfinite(f_sh)) and np.isfinite(r_sh)
        assert np.all(f_sh[1:8] == 0.0)
        if length > 0:
            assert r_sh == pytest.approx(2.2 / 2.8, rel=1e-5)

    # 3. Constant surprisal (zero std, zero lag1 denominator, zero diffs)
    s_const = np.full(25, 3.5, dtype=np.float32)
    e_const = np.full(25, 2.0, dtype=np.float32)
    x_const = np.full(25, 4.0, dtype=np.float32)
    f_c, r_c = w5._diveye_stats_from_surprisals(s_const, e_const, x_const)
    assert np.all(np.isfinite(f_c)) and np.isfinite(r_c)
    assert f_c[0] == pytest.approx(3.5, abs=1e-6)
    assert np.all(f_c[1:8] == 0.0)
    assert r_c == pytest.approx(3.5 / 4.0, rel=1e-6)

    # 4. Zero cross-perplexity denominator guard
    f_z, r_z = w5._diveye_stats_from_surprisals(
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
        np.zeros(3, dtype=np.float32),
    )
    assert np.all(np.isfinite(f_z)) and np.isfinite(r_z)

    # 5. Binoculars ratio direction + W5 logit inversion -(binoc - 0.90) * 10.0:
    # AI text has lower performer surprisal relative to observer cross-perplexity => lower ratio => HIGHER AI logit
    _, ratio_ai = w5._diveye_stats_from_surprisals(
        np.array([1.2, 1.3, 1.1, 1.4, 1.2], dtype=np.float32),
        np.array([1.5, 1.4, 1.6, 1.5, 1.5], dtype=np.float32),
        np.array([2.2, 2.3, 2.1, 2.4, 2.2], dtype=np.float32),
    )
    _, ratio_human = w5._diveye_stats_from_surprisals(
        np.array([3.6, 4.1, 2.9, 4.5, 3.8], dtype=np.float32),
        np.array([3.0, 3.5, 2.8, 3.9, 3.2], dtype=np.float32),
        np.array([3.5, 3.9, 2.8, 4.2, 3.6], dtype=np.float32),
    )
    assert ratio_ai < ratio_human
    logit_ai = -(ratio_ai - 0.90) * 10.0
    logit_human = -(ratio_human - 0.90) * 10.0
    assert logit_ai > 0.0 > logit_human
    assert logit_ai > logit_human


def test_w5_ext_desklib_bar_and_ext_radar_inverted_logit_convention():
    """Verify Desklib contamination bar metadata and RADAR inverted-label z_ai = lg[:,0] - lg[:,1]."""
    src = W5_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(W5_SCRIPT))

    desklib_meta_lit: Dict[str, Any] = {}
    radar_meta_lit: Dict[str, Any] = {}
    radar_has_inverted_diff = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_ext_desklib":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for k, v in zip(sub.keys, sub.values):
                        if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                            desklib_meta_lit[str(k.value)] = v.value
        if isinstance(node, ast.FunctionDef) and node.name == "run_ext_radar":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for k, v in zip(sub.keys, sub.values):
                        if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                            radar_meta_lit[str(k.value)] = v.value
            fn_src = ast.get_source_segment(src, node) or ""
            if "lg[:, 0] - lg[:, 1]" in fn_src:
                radar_has_inverted_diff = True

    assert desklib_meta_lit.get("trained_on_raid") is True
    assert desklib_meta_lit.get("barred_from_raid_ood_claims") is True
    assert p_report2.is_barred_from_raid_ood("ext_desklib", desklib_meta_lit) is True

    assert radar_has_inverted_diff is True
    assert radar_meta_lit.get("inverted_label_fix_applied") is True
    assert radar_meta_lit.get("trained_on_raid") is False
    assert radar_meta_lit.get("barred_from_raid_ood_claims") is False
    assert p_report2.is_barred_from_raid_ood("ext_radar", radar_meta_lit) is False

    # Mathematical identity for RADAR inverted-label convention: sigmoid(z_0 - z_1) == softmax([z_0, z_1])[0]
    rng = np.random.default_rng(7)
    raw_logits = rng.normal(0.0, 3.0, size=(50, 2))
    z_ai = raw_logits[:, 0] - raw_logits[:, 1]
    p_sigmoid = 1.0 / (1.0 + np.exp(-z_ai))
    shifted = raw_logits - raw_logits.max(axis=1, keepdims=True)
    p_softmax_idx0 = np.exp(shifted[:, 0]) / np.exp(shifted).sum(axis=1)
    np.testing.assert_allclose(p_sigmoid, p_softmax_idx0, atol=1e-12)
    # Strongly AI row (idx 0 > idx 1) -> P(AI) > 0.5; strongly Human row (idx 1 > idx 0) -> P(AI) < 0.5
    assert (1.0 / (1.0 + np.exp(-(4.0 - (-2.0))))) > 0.99
    assert (1.0 / (1.0 + np.exp(-(-2.0 - 4.0)))) < 0.01


# ---------------------------------------------------------------------------
# 4. W6 pure_numpy_auroc & pure_numpy_logreg_cv_auroc
# ---------------------------------------------------------------------------

def test_w6_pure_numpy_auroc_exact_ties_separation_and_random():
    """Verify W6 Mann-Whitney U AUROC on perfect separation, ties, edge cases, and random scores."""
    w6 = _load_module("parsec_test_w6_math", W6_SCRIPT)

    # Perfect and inverted separation
    y = np.array([0, 0, 0, 1, 1, 1])
    assert w6.pure_numpy_auroc(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) == pytest.approx(1.0)
    assert w6.pure_numpy_auroc(y, np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])) == pytest.approx(0.0)

    # All-tied scores -> exactly 0.5
    assert w6.pure_numpy_auroc(y, np.full(6, 0.42)) == pytest.approx(0.5)

    # Mixed partial ties vs exact O(N^2) pairwise Mann-Whitney U reference
    rng = np.random.default_rng(123)
    for _ in range(10):
        yy = rng.integers(0, 2, size=40)
        if not ((yy == 0).any() and (yy == 1).any()):
            continue
        # Discrete score grid forces heavy ties
        ss = rng.integers(-2, 4, size=40).astype(float)
        pos_s = ss[yy == 1][:, None]
        neg_s = ss[yy == 0][None, :]
        ref_u = float(np.mean((pos_s > neg_s) + 0.5 * (pos_s == neg_s)))
        assert w6.pure_numpy_auroc(yy, ss) == pytest.approx(ref_u, abs=1e-12)
        assert w6.pure_numpy_auroc(yy, ss) == pytest.approx(p_met.auroc(yy, ss), abs=1e-12)

    # Single-class edge cases -> 0.5
    assert w6.pure_numpy_auroc(np.zeros(5, dtype=int), np.arange(5, dtype=float)) == pytest.approx(0.5)
    assert w6.pure_numpy_auroc(np.ones(5, dtype=int), np.arange(5, dtype=float)) == pytest.approx(0.5)

    # Random uninformative scores -> near 0.5
    y_big = np.repeat([0, 1], 1000)
    s_rand = rng.normal(0.0, 1.0, size=2000)
    au_rand = w6.pure_numpy_auroc(y_big, s_rand)
    assert 0.45 <= au_rand <= 0.55


def test_w6_pure_numpy_logreg_cv_auroc_separable_vs_noise():
    """Verify 5-fold out-of-fold Newton-IRLS logreg AUROC distinguishes separable signal from noise."""
    w6 = _load_module("parsec_test_w6_logreg", W6_SCRIPT)
    rng = np.random.default_rng(2026)

    n = 300
    y = np.concatenate([np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)])

    # Separable 4-feature matrix (+ one constant column to test zero-variance guard)
    X_sep = rng.normal(0.0, 1.0, size=(n, 4))
    X_sep[y == 1, 0] += 2.2
    X_sep[y == 1, 1] -= 1.6
    X_sep[:, 3] = 5.0  # constant feature must not produce NaN/LinAlgError
    au_sep_1 = w6.pure_numpy_logreg_cv_auroc(X_sep, y, l2=1.0, seed=w6.SEED_H4)
    au_sep_2 = w6.pure_numpy_logreg_cv_auroc(X_sep, y, l2=1.0, seed=w6.SEED_H4)
    assert au_sep_1 == pytest.approx(au_sep_2, abs=1e-12)  # deterministic
    assert au_sep_1 > 0.92

    # Pure noise independent of y -> well below early-kill threshold 0.60
    X_noise = rng.normal(0.0, 1.0, size=(n, 4))
    au_noise = w6.pure_numpy_logreg_cv_auroc(X_noise, y, l2=1.0, seed=w6.SEED_H4)
    assert np.isfinite(au_noise)
    assert au_noise < 0.60


# ---------------------------------------------------------------------------
# 5. Sharded H4 ingestion (s0of4..s3of4) + w6_pilot_report.json discovery in W7
# ---------------------------------------------------------------------------

def _make_synthetic_h4_arrays(seed: int = 42) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cal, n_clean, n_para, n_esl = 80, 48, 48, 48
    n = n_cal + n_clean + n_para + n_esl
    vel_splits = np.array(["calib_vel"] * n_cal + ["eval_vel"] * (n - n_cal), dtype=str)
    vel_strata = np.array(
        ["calib_clean"] * n_cal
        + ["eval_clean_raid"] * n_clean
        + ["eval_paraphrase"] * n_para
        + ["eval_esl"] * n_esl,
        dtype=str,
    )
    y = np.concatenate(
        [
            np.arange(n_cal) % 2,
            np.arange(n_clean) % 2,
            np.arange(n_para) % 2,
            np.zeros(n_esl, dtype=int),
        ]
    ).astype(np.int32)
    is_esl = vel_strata == "eval_esl"
    base_z = (np.where(y == 1, 2.0, -2.0) + rng.normal(0.0, 0.9, size=n)).astype(np.float32)
    base_z[is_esl] += 1.3
    logit_vel = np.where(is_esl, rng.normal(1.9, 0.3, size=n), rng.normal(0.35, 0.25, size=n)).astype(np.float32)
    delta_ppl = np.where(is_esl, rng.normal(0.38, 0.08, size=n), rng.normal(0.05, 0.05, size=n)).astype(np.float32)
    traj_var = rng.uniform(0.04, 0.55, size=n).astype(np.float32)
    return {
        "doc_ids": np.array([f"h4_doc_{i}" for i in range(n)], dtype=str),
        "source_ids": np.array([f"h4_src_{i // 2}" for i in range(n)], dtype=str),
        "vel_splits": vel_splits,
        "vel_strata": vel_strata,
        "y_true": y,
        "is_esl": is_esl,
        "base_logit": base_z,
        "mean_para_logit": (base_z - logit_vel).astype(np.float32),
        "logit_velocity": logit_vel,
        "signed_velocity": (-logit_vel).astype(np.float32),
        "traj_variance": traj_var,
        "ppl_orig": rng.uniform(10.0, 45.0, size=n).astype(np.float32),
        "mean_ppl_para": rng.uniform(7.0, 38.0, size=n).astype(np.float32),
        "delta_ppl": delta_ppl,
    }


def _save_h4_slice(path: Path, arrays: Dict[str, np.ndarray], idx: np.ndarray, shard_idx: int, num_shards: int) -> None:
    meta = {
        "stage": "W6_full",
        "m": 4,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n_docs": int(len(idx)),
    }
    np.savez_compressed(
        path,
        **{k: v[idx] for k, v in arrays.items()},
        metadata_json=np.array(json.dumps(meta, sort_keys=True)),
    )


def test_w7_sharded_h4_velocity_matches_monolithic_and_finds_out_dir_pilot_report(tmp_path: Path):
    """Sharded h4_velocity_s0of4..s3of4.npz matches monolithic exactly & finds w6_pilot_report.json in out_dir."""
    w7 = _load_module("parsec_test_w7_h4", W7_SCRIPT)
    arrays = _make_synthetic_h4_arrays(seed=77)
    n = len(arrays["doc_ids"])

    # 1. Monolithic archive
    mono_dir = tmp_path / "mono_preds"
    mono_dir.mkdir()
    _save_h4_slice(mono_dir / "h4_velocity.npz", arrays, np.arange(n), shard_idx=0, num_shards=1)
    pilot_payload = {
        "stage": "W6_pilot",
        "auroc_gate_metric": 0.81234,
        "threshold": 0.60,
        "gate_passed": True,
        "verdict": "PILOT_PASS",
    }
    (mono_dir / "w6_pilot_report.json").write_text(json.dumps(pilot_payload) + "\n", encoding="utf-8")
    res_mono = w7.analyze_h4_velocity(mono_dir, n_resamples=100)

    # 2. 4-shard archive (exact w6_h4_velocity.py --stage full --num-shards 4 convention)
    #    with w6_pilot_report.json placed in a SEPARATE out_dir (not pred_dir or pred_dir.parent!)
    shard_dir = tmp_path / "sharded_preds"
    shard_dir.mkdir()
    separate_out_dir = tmp_path / "separate_out"
    separate_out_dir.mkdir()
    (separate_out_dir / "w6_pilot_report.json").write_text(json.dumps(pilot_payload) + "\n", encoding="utf-8")

    splits = np.array_split(np.arange(n), 4)
    for s_idx, idx in enumerate(splits):
        _save_h4_slice(
            shard_dir / f"h4_velocity_s{s_idx}of4.npz",
            arrays,
            idx,
            shard_idx=s_idx,
            num_shards=4,
        )

    res_sharded = w7.analyze_h4_velocity(shard_dir, n_resamples=100, out_dir=separate_out_dir)

    assert res_sharded["available"] is True
    assert res_sharded["files"] == [f"h4_velocity_s{i}of4.npz" for i in range(4)]
    assert res_sharded["shard_info"]["is_sharded"] is True
    assert res_sharded["shard_info"]["n_shards_found"] == 4
    assert res_sharded["shard_info"]["expected_shards"] == 4
    assert res_sharded["shard_info"]["shards_complete"] is True
    assert res_sharded["shard_info"]["n_duplicates_dropped"] == 0
    assert res_sharded["pilot_verdict"] == "PILOT_PASS"
    assert res_sharded["pilot_auroc"] == pytest.approx(0.81234)
    assert res_sharded["pilot_report_file"] == "w6_pilot_report.json"

    for key in (
        "n_calib_vel",
        "n_eval_vel",
        "esl_fpr_base",
        "esl_fpr_vel",
        "rel_esl_fpr_reduction",
        "para_ece_base",
        "para_ece_vel",
        "rel_k2_ece_reduction",
        "abs_k2_ece_gain",
    ):
        assert res_sharded[key] == pytest.approx(res_mono[key], abs=1e-12), f"mismatch on {key}"

    # 3. Coexistence guard: if monolithic AND stale shards coexist, monolithic wins (zero double-counting!)
    mixed_dir = tmp_path / "mixed_preds"
    mixed_dir.mkdir()
    _save_h4_slice(mixed_dir / "h4_velocity.npz", arrays, np.arange(n), shard_idx=0, num_shards=1)
    for s_idx, idx in enumerate(splits):
        _save_h4_slice(mixed_dir / f"h4_velocity_s{s_idx}of4.npz", arrays, idx, shard_idx=s_idx, num_shards=4)
    res_mixed = w7.analyze_h4_velocity(mixed_dir, n_resamples=100)
    assert res_mixed["files"] == ["h4_velocity.npz"]
    assert res_mixed["n_calib_vel"] == res_mono["n_calib_vel"]
    assert res_mixed["n_eval_vel"] == res_mono["n_eval_vel"]

    # 4. Numeric shard ordering with >= 10 shards (s2of12 must precede s10of12)
    twelve_dir = tmp_path / "twelve_preds"
    twelve_dir.mkdir()
    for s_idx, idx in enumerate(np.array_split(np.arange(n), 12)):
        _save_h4_slice(twelve_dir / f"h4_velocity_s{s_idx}of12.npz", arrays, idx, shard_idx=s_idx, num_shards=12)
    resolved, sinfo = w7._resolve_h4_files(twelve_dir)
    assert [p.name for p in resolved] == [f"h4_velocity_s{i}of12.npz" for i in range(12)]
    assert sinfo["shards_complete"] is True
    assert sinfo["shard_indices"] == list(range(12))

    # 5. PILOT_KILL report in separate out_dir with NO h4_velocity*.npz
    empty_preds = tmp_path / "empty_h4_preds"
    empty_preds.mkdir()
    kill_out = tmp_path / "kill_out"
    kill_out.mkdir()
    (kill_out / "w6_pilot_report.json").write_text(
        json.dumps({"stage": "W6_pilot", "auroc_gate_metric": 0.53, "gate_passed": False, "verdict": "PILOT_KILL"}),
        encoding="utf-8",
    )
    res_kill = w7.analyze_h4_velocity(empty_preds, n_resamples=100, out_dir=kill_out)
    assert res_kill["available"] is False
    assert res_kill["pilot_verdict"] == "PILOT_KILL"
    assert res_kill["pilot_auroc"] == pytest.approx(0.53)


# ---------------------------------------------------------------------------
# 6. Full 19-run multi-seed matrix & partial/absent optional runs in W7
# ---------------------------------------------------------------------------

def test_w7_full_19_run_multiseed_matrix_and_partial_optional_runs(tmp_path: Path):
    """Verify W7 aggregates 3 seeds (42, 1337, 2026) across all 19 runs without collisions, and degrades cleanly on partial subsets."""
    w7 = _load_module("parsec_test_w7_ms", W7_SCRIPT)
    e2e = _load_module("parsec_test_e2e_helper", REPO_ROOT / "tests" / "phase2" / "test_w7_pipeline_e2e.py")

    rng = np.random.default_rng(20261204)
    sp = e2e._build_synthetic_spine(rng)
    n = sp["n"]
    y = sp["y_true"]
    dose_k = sp["dose_k"].astype(np.float64)
    splits = sp["split_names"]
    attacks = sp["attacks"]
    esl_group = sp["esl_group"]

    base_arrays = {
        k: sp[k]
        for k in (
            "doc_ids",
            "source_ids",
            "split_names",
            "domains",
            "attacks",
            "models",
            "is_ood_generator",
            "dose_k",
            "paraphraser",
            "esl_group",
            "edited",
            "y_true",
            "style_features",
        )
    }
    cos_to_root = np.where(dose_k == 0, 1.0, np.clip(1.0 - 0.08 * dose_k, 0.5, 1.0)).astype(np.float32)
    base_arrays["cos_to_root"] = cos_to_root

    def _make_logits(qual: float, seed_off: int) -> np.ndarray:
        r = np.random.default_rng(5000 + seed_off)
        sign = np.where(y == 1, 1.0, -1.0)
        z = sign * qual * 1.5 + r.normal(0.0, 0.85, size=n)
        para = (attacks == "paraphrase") | (dose_k > 0)
        z = np.where(para, sign * np.maximum(0.2, qual - 0.5 * np.maximum(dose_k, 1.0)) + r.normal(0.0, 1.3, size=n), z)
        is_esl_nn = (splits == "esl") & (~np.isin(esl_group, ["persuade_native", "native_locness"]))
        z = np.where(is_esl_nn, z + 1.3, z)
        return z.astype(np.float32)

    def _make_pca32(seed_off: int) -> np.ndarray:
        r = np.random.default_rng(6000 + seed_off)
        p = r.normal(0.0, 0.8, size=(n, 32)).astype(np.float32)
        shifted = (attacks == "paraphrase") | (dose_k > 0)
        p[shifted, 0] += 2.0
        return p

    # Build ALL 19 canonical Phase 2 runs
    pred_full = tmp_path / "preds_19"
    pred_full.mkdir()
    diveye = rng.normal(0.0, 0.35, size=(n, 10)).astype(np.float32)
    diveye[:, 0] += (dose_k * 1.3).astype(np.float32)
    binoc = (0.95 - 0.18 * y + 0.03 * dose_k + rng.normal(0.0, 0.05, size=n)).astype(np.float32)

    np.savez_compressed(
        pred_full / "zs_surprisal.npz",
        **base_arrays,
        logits=(-(binoc - 0.90) * 10.0).astype(np.float32),
        diveye_features=diveye,
        binoculars_score=binoc,
        metadata_json=np.array(json.dumps({"run_id": "zs_surprisal", "model_key": "zs_surprisal", "trained_on_raid": False, "barred_from_raid_ood_claims": False, "n_docs": n})),
    )
    np.savez_compressed(
        pred_full / "ext_desklib.npz",
        **base_arrays,
        logits=_make_logits(2.7, 90),
        metadata_json=np.array(json.dumps({"run_id": "ext_desklib", "model_key": "ext_desklib", "trained_on_raid": True, "barred_from_raid_ood_claims": True, "n_docs": n})),
    )
    np.savez_compressed(
        pred_full / "ext_radar.npz",
        **base_arrays,
        logits=_make_logits(1.8, 91),
        metadata_json=np.array(json.dumps({"run_id": "ext_radar", "model_key": "ext_radar", "inverted_label_fix_applied": True, "trained_on_raid": False, "barred_from_raid_ood_claims": False, "n_docs": n})),
    )

    trained_matrix: List[Tuple[str, str, int, float]] = [
        ("mbert_large", "clean_fit", 42, 2.30),
        ("mbert_large", "clean_fit", 1337, 2.28),
        ("mbert_large", "clean_fit", 2026, 2.33),
        ("mbert_large", "para_aug", 42, 2.45),
        ("mbert_large", "para_aug", 1337, 2.42),
        ("mbert_large", "para_aug", 2026, 2.48),
        ("deberta_large", "clean_fit", 42, 2.20),
        ("deberta_large", "clean_fit", 1337, 2.18),
        ("deberta_large", "clean_fit", 2026, 2.23),
        ("deberta_large", "para_aug", 42, 2.35),
        ("kev_fitted", "clean_fit", 42, 2.10),
        ("kev_fitted", "clean_fit", 1337, 2.08),
        ("kev_fitted", "clean_fit", 2026, 2.13),
        ("kev_fitted", "para_aug", 42, 2.25),
        ("kev_fitted", "para_aug", 1337, 2.22),
        ("kev_fitted", "para_aug", 2026, 2.27),
    ]
    assert len(trained_matrix) + 3 == 19

    for idx, (mk, reg, sd, qual) in enumerate(trained_matrix):
        rid = f"{mk}_{reg}_s{sd}"
        meta = {
            "run_id": rid,
            "model_key": mk,
            "regime": reg,
            "seed": sd,
            "trained_on_raid": True,
            "barred_from_raid_ood_claims": False,
            "pca_fit_split": "calib_fit",
            "n_docs": n,
        }
        np.savez_compressed(
            pred_full / f"{rid}.npz",
            **base_arrays,
            logits=_make_logits(qual, idx + 1),
            pca32=_make_pca32(idx + 1),
            metadata_json=np.array(json.dumps(meta, sort_keys=True)),
        )

    # Also add 4-shard H4 velocity archives + pilot report in out_dir
    out_full = tmp_path / "out_19"
    out_full.mkdir()
    h4_arrs = _make_synthetic_h4_arrays(seed=99)
    for s_idx, idxs in enumerate(np.array_split(np.arange(len(h4_arrs["doc_ids"])), 4)):
        _save_h4_slice(pred_full / f"h4_velocity_s{s_idx}of4.npz", h4_arrs, idxs, shard_idx=s_idx, num_shards=4)
    (out_full / "w6_pilot_report.json").write_text(
        json.dumps({"stage": "W6_pilot", "auroc_gate_metric": 0.77, "gate_passed": True, "verdict": "PILOT_PASS"}),
        encoding="utf-8",
    )

    summary_19 = w7.run_w7_pipeline(
        pred_dir=pred_full,
        out_dir=out_full,
        n_resamples=100,
        min_stratum_size=10,
        skip_figures=True,
    )

    assert len(summary_19["runs"]) == 19
    assert summary_19["defense_pareto_comparison"]["primary_run_id"] == "mbert_large_clean_fit_s42"
    # Must select mbert_large_para_aug_s42 (same backbone, seed 42), NOT deberta_large_para_aug_s42!
    assert summary_19["defense_pareto_comparison"]["para_aug_run_id"] == "mbert_large_para_aug_s42"
    assert summary_19["h4_velocity"]["available"] is True
    assert summary_19["h4_velocity"]["shard_info"]["n_shards_found"] == 4
    assert summary_19["h4_velocity"]["pilot_verdict"] == "PILOT_PASS"

    sagg = summary_19["seed_aggregates"]
    assert set(sagg.keys()) == {
        "mbert_large_clean_fit",
        "mbert_large_para_aug",
        "deberta_large_clean_fit",
        "deberta_large_para_aug",
        "kev_fitted_clean_fit",
        "kev_fitted_para_aug",
        "zs_surprisal",
        "ext_desklib",
        "ext_radar",
    }
    for g3 in ("mbert_large_clean_fit", "mbert_large_para_aug", "deberta_large_clean_fit", "kev_fitted_clean_fit", "kev_fitted_para_aug"):
        assert sagg[g3]["seeds"] == [42, 1337, 2026]
        assert sagg[g3]["n_seeds"] == 3
        assert sagg[g3]["h1_strata"]["eval_clean_id"]["auroc"]["n"] == 3
        assert sagg[g3]["h1_strata"]["eval_clean_id"]["auroc"]["std"] >= 0.0
    assert sagg["deberta_large_para_aug"]["seeds"] == [42]
    assert sagg["deberta_large_para_aug"]["n_seeds"] == 1
    assert sagg["ext_desklib"]["barred_from_raid_ood_claims"] is True
    assert sagg["ext_desklib"]["h1_strata"]["eval_clean_ood"]["excluded_from_raid_ood_claims"] is True
    assert "auroc" in sagg["ext_desklib"]["h1_strata"]["mage_ood"]

    # Partial subset test: absent optional runs (no deberta_large_para_aug, no kev_fitted, no zs_surprisal, no H4)
    pred_partial = tmp_path / "preds_partial"
    pred_partial.mkdir()
    for fname in ("mbert_large_clean_fit_s42.npz", "mbert_large_clean_fit_s1337.npz", "ext_radar.npz"):
        (pred_partial / fname).write_bytes((pred_full / fname).read_bytes())

    out_partial = tmp_path / "out_partial"
    summary_partial = w7.run_w7_pipeline(
        pred_dir=pred_partial,
        out_dir=out_partial,
        n_resamples=100,
        min_stratum_size=10,
        skip_figures=True,
    )
    assert set(summary_partial["runs"].keys()) == {
        "mbert_large_clean_fit_s42",
        "mbert_large_clean_fit_s1337",
        "ext_radar",
    }
    assert summary_partial["seed_aggregates"]["mbert_large_clean_fit"]["seeds"] == [42, 1337]
    assert summary_partial["defense_pareto_comparison"]["para_aug"] is None
    assert summary_partial["gates"]["P2-F2"]["status"] == "not_yet_run"
    assert summary_partial["gates"]["P2-F6"]["status"] == "not_yet_run"
    assert summary_partial["h4_velocity"]["available"] is False
    assert summary_partial["h4_velocity"]["pilot_verdict"] == "NOT_RUN"
