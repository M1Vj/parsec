"""End-to-end integration tests for Stage W7 (experiments/phase2/w7_run_analysis.py)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

from parsec.manifest import verify_manifest
from parsec.report_p2 import sanitize_gfm_cell, validate_gfm_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]
W7_SCRIPT = REPO_ROOT / "experiments" / "phase2" / "w7_run_analysis.py"
FIGS_SCRIPT = REPO_ROOT / "experiments" / "phase2" / "make_figures_p2.py"

EXPECTED_FIGURE_FILES = [
    "fig1_esl_fpr_disparity.png",
    "fig1_esl_fpr_disparity.svg",
    "fig2_recursive_survival.png",
    "fig2_recursive_survival.svg",
    "fig3_defense_pareto.png",
    "fig3_defense_pareto.svg",
    "fig4_kev_and_h4_diagnostics.png",
    "fig4_kev_and_h4_diagnostics.svg",
]

EXPECTED_CSV_TABLES = [
    "tables/table_main.csv",
    "tables/table_unicode_norm.csv",
    "tables/table_esl.csv",
    "tables/table_esl_groups.csv",
    "tables/table_survival.csv",
    "tables/table_defenses.csv",
    "tables/table_h4_velocity.csv",
    "tables/table_gates.csv",
]


def _load_w7_module():
    spec = importlib.util.spec_from_file_location("w7_run_analysis_mod", W7_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_spine(rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Build a realistic compact multi-split spine matching W1/W2/W3/W4/W5 schemas."""
    rows: List[Dict[str, Any]] = []

    def _style_vec(cluster_id: int, tok_len: float) -> np.ndarray:
        # 4 well-separated style clusters in columns [3,4,5,6,7,9] so K-means finds K=4 cleanly
        centers = [
            [0.35, 10.0, 2.0, 0.03, 0.02, 0.001],
            [0.55, 18.0, 5.0, 0.06, 0.05, 0.005],
            [0.75, 28.0, 9.0, 0.09, 0.08, 0.015],
            [0.90, 38.0, 14.0, 0.13, 0.12, 0.030],
        ]
        c = centers[cluster_id % 4]
        jitter = rng.normal(0.0, 0.01, size=6)
        return np.array(
            [
                tok_len * 4.0,
                tok_len / 1.33,
                tok_len,
                max(0.05, c[0] + jitter[0]),
                max(2.0, c[1] + jitter[1] * 20.0),
                max(0.1, c[2] + jitter[2] * 5.0),
                max(0.0, c[3] + jitter[3]),
                max(0.0, c[4] + jitter[4]),
                0.01,
                max(0.0, c[5] + jitter[5]),
            ],
            dtype=np.float32,
        )

    def _add(
        doc_id: str,
        source_id: str,
        split_name: str,
        domain: str,
        attack: str,
        model: str,
        is_ood: bool,
        dose_k: int,
        paraphraser: str,
        esl_group: str,
        edited: int,
        y: int,
        cluster_id: int,
        tok_len: float,
    ) -> None:
        rows.append(
            {
                "doc_id": doc_id,
                "source_id": source_id,
                "split_name": split_name,
                "domain": domain,
                "attack": attack,
                "model": model,
                "is_ood_generator": is_ood,
                "dose_k": dose_k,
                "paraphraser": paraphraser,
                "esl_group": esl_group,
                "edited": edited,
                "y_true": y,
                "style": _style_vec(cluster_id, tok_len),
                "cluster_id": cluster_id,
            }
        )

    # 1. calib_fit (160 docs: 80 human + 80 AI across 4 balanced style clusters -> 20 humans/cluster)
    for i in range(160):
        y = i % 2
        cl = (i // 2) % 4
        _add(
            f"cfit_{i}", f"src_cfit_{i // 2}", "calib_fit", "news", "none",
            "human" if y == 0 else "chatgpt", False, 0, "none", "", 0, y, cl, 120.0 + 70.0 * cl,
        )

    # 2. calib_conf (240 docs: 120 human + 120 AI across 4 balanced style clusters)
    for i in range(240):
        y = i % 2
        cl = (i // 2) % 4
        _add(
            f"cconf_{i}", f"src_cconf_{i // 2}", "calib_conf", "wiki", "none",
            "human" if y == 0 else "chatgpt", False, 0, "none", "", 0, y, cl, 120.0 + 70.0 * cl,
        )

    # 3. eval: clean ID (80), clean OOD AI (40), DIPPER paraphrase (60), homoglyph (30),
    #    zero_width_space (30), perplexity_misspelling (20), native academic abstracts/poetry (30)
    for i in range(80):
        y = i % 2
        cl = (i // 2) % 4
        dom = "abstracts" if (y == 0 and i < 30) else ("poetry" if (y == 0 and i < 60) else "news")
        _add(
            f"ev_clean_{i}", f"src_ev_{i // 2}", "eval", dom, "none",
            "human" if y == 0 else "chatgpt", False, 0, "none", "", 0, y, cl, 150.0 + 60.0 * cl,
        )
    for i in range(40):
        cl = i % 4
        _add(
            f"ev_ood_{i}", f"src_ev_ood_{i}", "eval", "books", "none",
            "gpt4", True, 0, "none", "", 0, 1, cl, 200.0 + 40.0 * cl,
        )
    for i in range(60):
        y = i % 2
        cl = (i // 2) % 4
        _add(
            f"ev_dip_{i}", f"src_ev_{i // 2}", "eval", "news", "paraphrase",
            "human" if y == 0 else "chatgpt", False, 1, "none", "", 0, y, cl, 160.0 + 50.0 * cl,
        )
    for att_idx, att in enumerate(("homoglyph", "zero_width_space")):
        for i in range(30):
            y = i % 2
            cl = i % 4
            did = f"ev_{att}_{i}"
            sid = f"src_uni_{att_idx}_{i // 2}"
            _add(
                did, sid, "eval", "reviews", att,
                "human" if y == 0 else "chatgpt", False, 0, "none", "", 0, y, cl, 180.0,
            )
            # Paired P0-2 inference-NFKC normalized copy
            _add(
                f"{did}_nfkc", sid, "eval_unicode_norm", "reviews", att,
                "human" if y == 0 else "chatgpt", False, 0, "none", "", 0, y, cl, 180.0,
            )
    for i in range(20):
        _add(
            f"ev_typo_{i}", f"src_typo_{i}", "eval", "reddit", "perplexity_misspelling",
            "chatgpt", False, 0, "none", "", 0, 1, i % 4, 170.0,
        )

    # 4. calib_traj (k=0..4 with qwen25; 20 docs per dose = 100 docs)
    for kv in range(5):
        for i in range(20):
            y = i % 2
            cl = i % 4
            _add(
                f"ctraj_k{kv}_{i}", f"src_ctraj_{i}", "calib_traj", "news",
                "none" if kv == 0 else f"traj_qwen25_k{kv}",
                "human" if y == 0 else "chatgpt", False, kv,
                "root" if kv == 0 else "qwen25", "", 0, y, cl, 180.0,
            )

    # 5. eval_traj (k=0 root + k=1..4 unseen olmo2 & mistral; 180 docs total)
    for i in range(20):
        y = i % 2
        _add(
            f"etraj_k0_{i}", f"src_etraj_{i}", "eval_traj", "news", "none",
            "human" if y == 0 else "chatgpt", False, 0, "root", "", 0, y, i % 4, 180.0,
        )
    for pname in ("olmo2", "mistral"):
        for kv in range(1, 5):
            for i in range(20):
                y = i % 2
                _add(
                    f"etraj_{pname}_k{kv}_{i}", f"src_etraj_{i}", "eval_traj", "news",
                    f"traj_{pname}_k{kv}", "human" if y == 0 else "chatgpt", False, kv,
                    pname, "", 0, y, i % 4, 180.0,
                )

    # 6. esl (all CEFR raw/edited + ELLIPSE + PERSUADE ELL/Native + LOCNESS Native; 160 human docs)
    esl_specs = [
        ("cefr_A", 0, 0),
        ("cefr_A_edited", 1, 0),
        ("cefr_B", 0, 1),
        ("cefr_B_edited", 1, 1),
        ("cefr_C", 0, 2),
        ("cefr_C_edited", 1, 2),
        ("ellipse_ell", 0, 0),
        ("persuade_ell", 0, 1),
        ("persuade_native", 0, 3),
        ("native_locness", 0, 3),
    ]
    for gname, ed, cl in esl_specs:
        for i in range(16):
            _add(
                f"esl_{gname}_{i}", f"src_esl_{gname}_{i}", "esl", "esl", "none",
                "human", False, 0, "none", gname, ed, 0, cl, 140.0 + 55.0 * cl,
            )

    # 7. mage (60 docs balanced human/AI)
    for i in range(60):
        y = i % 2
        _add(
            f"mage_{i}", f"src_mage_{i}", "mage", "mage", "none",
            "human" if y == 0 else "mage_ai", True, 0, "none", "", 0, y, i % 4, 210.0,
        )

    n = len(rows)
    return {
        "doc_ids": np.array([r["doc_id"] for r in rows], dtype=str),
        "source_ids": np.array([r["source_id"] for r in rows], dtype=str),
        "split_names": np.array([r["split_name"] for r in rows], dtype=str),
        "domains": np.array([r["domain"] for r in rows], dtype=str),
        "attacks": np.array([r["attack"] for r in rows], dtype=str),
        "models": np.array([r["model"] for r in rows], dtype=str),
        "is_ood_generator": np.array([r["is_ood_generator"] for r in rows], dtype=bool),
        "dose_k": np.array([r["dose_k"] for r in rows], dtype=np.int32),
        "paraphraser": np.array([r["paraphraser"] for r in rows], dtype=str),
        "esl_group": np.array([r["esl_group"] for r in rows], dtype=str),
        "edited": np.array([r["edited"] for r in rows], dtype=np.int32),
        "y_true": np.array([r["y_true"] for r in rows], dtype=np.int32),
        "style_features": np.vstack([r["style"] for r in rows]).astype(np.float32),
        "cluster_id": np.array([r["cluster_id"] for r in rows], dtype=np.int32),
        "n": n,
    }


def _write_full_synthetic_pred_dir(
    pred_dir: Path,
    include_para_aug: bool = True,
    include_bge_cosine: bool = True,
    h4_mode: str = "pass",
) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261204)
    sp = _build_synthetic_spine(rng)
    n = sp["n"]

    y = sp["y_true"]
    dose_k = sp["dose_k"].astype(np.float64)
    splits = sp["split_names"]
    attacks = sp["attacks"]
    esl_group = sp["esl_group"]

    # Synthetic BGE semantic cosine similarity decaying smoothly with dose k (k=0 -> 1.0)
    cos_to_root = np.clip(
        1.0 - 0.08 * dose_k + rng.normal(0.0, 0.015, size=n), 0.45, 1.0
    ).astype(np.float32)
    cos_to_root = np.where(dose_k == 0, 1.0, cos_to_root).astype(np.float32)

    # DivEye surprisal-rhythm features correlated with dose_k (so D-QATS recovers dose rho > 0.6)
    diveye = rng.normal(0.0, 0.4, size=(n, 10)).astype(np.float32)
    diveye[:, 0] += (dose_k * 1.4).astype(np.float32)
    diveye[:, 1] -= (dose_k * 0.8).astype(np.float32)
    diveye[:, 4] += (y * 0.9 - dose_k * 0.5).astype(np.float32)
    binoc = (0.95 - 0.18 * y + 0.03 * dose_k + rng.normal(0.0, 0.05, size=n)).astype(np.float32)

    def _make_logits(quality: float, seed_offset: int, overconf: float = 1.6) -> np.ndarray:
        r = np.random.default_rng(1000 + seed_offset)
        sign = np.where(y == 1, 1.0, -1.0)
        z = sign * quality * overconf + r.normal(0.0, 0.85, size=n)
        # Paraphrase / multi-dose shift degrades signal while keeping high overconfidence
        para_mask = (attacks == "paraphrase") | (dose_k > 0)
        z = np.where(
            para_mask,
            sign * np.maximum(0.2, quality - 0.55 * np.maximum(dose_k, 1.0)) * overconf
            + r.normal(0.0, 1.4 + 0.35 * dose_k, size=n),
            z,
        )
        # Unicode raw attacks degrade signal; inference-NFKC restores signal!
        uni_raw = (splits == "eval") & np.isin(attacks, ["homoglyph", "zero_width_space"])
        uni_nfkc = splits == "eval_unicode_norm"
        z = np.where(uni_raw, sign * 0.5 + r.normal(0.0, 1.8, size=n), z)
        z = np.where(uni_nfkc, sign * quality * overconf + r.normal(0.0, 0.8, size=n), z)
        # ESL raw groups have elevated false-positive logits relative to native controls
        is_esl_non_native = (splits == "esl") & (~np.isin(esl_group, ["persuade_native", "native_locness"]))
        z = np.where(is_esl_non_native, z + 1.4, z)
        return z.astype(np.float32)

    def _make_pca32(seed_offset: int) -> np.ndarray:
        r = np.random.default_rng(2000 + seed_offset)
        p32 = r.normal(0.0, 0.8, size=(n, 32)).astype(np.float32)
        # Shift embeddings under paraphrase so density-ratio IRLS detects covariate shift
        shifted = (attacks == "paraphrase") | (dose_k > 0)
        p32[shifted, 0] += 2.2
        p32[shifted, 1] -= 1.6
        return p32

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
    if include_bge_cosine:
        base_arrays["cos_to_root"] = cos_to_root

    # 1. zs_surprisal.npz (W5)
    zs_meta = {
        "run_id": "zs_surprisal",
        "model_key": "zs_surprisal",
        "trained_on_raid": False,
        "barred_from_raid_ood_claims": False,
        "n_docs": n,
    }
    np.savez_compressed(
        pred_dir / "zs_surprisal.npz",
        **base_arrays,
        logits=(-(binoc - 0.90) * 10.0).astype(np.float32),
        diveye_features=diveye,
        binoculars_score=binoc,
        metadata_json=np.array(json.dumps(zs_meta, sort_keys=True)),
    )

    # 2. W3/W4 backbones: mbert_large (clean_fit + optional para_aug), deberta_large, kev_fitted
    backbone_specs = [
        ("mbert_large_clean_fit_s42", "mbert_large", "clean_fit", 2.3),
        ("deberta_large_clean_fit_s42", "deberta_large", "clean_fit", 2.2),
        ("kev_fitted_clean_fit_s42", "kev_fitted", "clean_fit", 2.1),
    ]
    if include_para_aug:
        backbone_specs.append(("mbert_large_para_aug_s42", "mbert_large", "para_aug", 2.45))

    for idx, (rid, mkey, regime, qual) in enumerate(backbone_specs):
        meta = {
            "run_id": rid,
            "model_key": mkey,
            "regime": regime,
            "seed": 42,
            "trained_on_raid": True,
            "barred_from_raid_ood_claims": False,
            "pca_fit_split": "calib_fit",
            "n_docs": n,
        }
        np.savez_compressed(
            pred_dir / f"{rid}.npz",
            **base_arrays,
            logits=_make_logits(qual, seed_offset=idx + 1, overconf=1.3 if regime == "para_aug" else 1.6),
            pca32=_make_pca32(seed_offset=idx + 1),
            metadata_json=np.array(json.dumps(meta, sort_keys=True)),
        )

    # 3. W5 External refs: ext_desklib (BARRED from RAID OOD!) & ext_radar
    desklib_meta = {
        "run_id": "ext_desklib",
        "model_key": "ext_desklib",
        "hf_repo": "desklib/ai-text-detector-v1.01",
        "trained_on_raid": True,
        "barred_from_raid_ood_claims": True,
        "n_docs": n,
    }
    np.savez_compressed(
        pred_dir / "ext_desklib.npz",
        **base_arrays,
        logits=_make_logits(2.8, seed_offset=10),
        metadata_json=np.array(json.dumps(desklib_meta, sort_keys=True)),
    )

    radar_meta = {
        "run_id": "ext_radar",
        "model_key": "ext_radar",
        "hf_repo": "TrustSafeAI/RADAR-Vicuna-7B",
        "inverted_label_fix_applied": True,
        "trained_on_raid": False,
        "barred_from_raid_ood_claims": False,
        "n_docs": n,
    }
    np.savez_compressed(
        pred_dir / "ext_radar.npz",
        **base_arrays,
        logits=_make_logits(1.9, seed_offset=11),
        metadata_json=np.array(json.dumps(radar_meta, sort_keys=True)),
    )

    # 4. W6 optional H4 velocity archive + pilot report
    if h4_mode == "pass":
        n_cal, n_ev_clean, n_ev_para, n_ev_esl = 60, 40, 40, 40
        n_h4 = n_cal + n_ev_clean + n_ev_para + n_ev_esl
        vel_splits = np.array(["calib_vel"] * n_cal + ["eval_vel"] * (n_h4 - n_cal), dtype=str)
        vel_strata = np.array(
            ["calib_clean"] * n_cal
            + ["eval_clean_raid"] * n_ev_clean
            + ["eval_paraphrase"] * n_ev_para
            + ["eval_esl"] * n_ev_esl,
            dtype=str,
        )
        y_h4 = np.concatenate(
            [
                np.arange(n_cal) % 2,
                np.arange(n_ev_clean) % 2,
                np.arange(n_ev_para) % 2,
                np.zeros(n_ev_esl, dtype=int),
            ]
        ).astype(np.int32)
        is_esl_h4 = vel_strata == "eval_esl"
        base_z_h4 = (np.where(y_h4 == 1, 2.0, -2.0) + rng.normal(0.0, 1.0, size=n_h4)).astype(np.float32)
        base_z_h4[is_esl_h4] += 1.2
        logit_vel = np.where(is_esl_h4, rng.normal(1.8, 0.3, size=n_h4), rng.normal(0.4, 0.25, size=n_h4)).astype(np.float32)
        delta_ppl = np.where(is_esl_h4, rng.normal(0.35, 0.08, size=n_h4), rng.normal(0.05, 0.05, size=n_h4)).astype(np.float32)
        traj_var = rng.uniform(0.05, 0.6, size=n_h4).astype(np.float32)

        h4_meta = {"stage": "W6_full", "m": 4, "n_docs": n_h4}
        np.savez_compressed(
            pred_dir / "h4_velocity.npz",
            doc_ids=np.array([f"h4_{i}" for i in range(n_h4)], dtype=str),
            source_ids=np.array([f"h4_src_{i // 2}" for i in range(n_h4)], dtype=str),
            vel_splits=vel_splits,
            vel_strata=vel_strata,
            y_true=y_h4,
            is_esl=is_esl_h4,
            base_logit=base_z_h4,
            mean_para_logit=(base_z_h4 - logit_vel).astype(np.float32),
            logit_velocity=logit_vel,
            signed_velocity=(-logit_vel).astype(np.float32),
            traj_variance=traj_var,
            ppl_orig=rng.uniform(10.0, 40.0, size=n_h4).astype(np.float32),
            mean_ppl_para=rng.uniform(8.0, 35.0, size=n_h4).astype(np.float32),
            delta_ppl=delta_ppl,
            metadata_json=np.array(json.dumps(h4_meta, sort_keys=True)),
        )
        (pred_dir.parent / "w6_pilot_report.json").write_text(
            json.dumps({"stage": "W6_pilot", "auroc_gate_metric": 0.78, "gate_passed": True, "verdict": "PILOT_PASS"}) + "\n",
            encoding="utf-8",
        )
    elif h4_mode == "kill":
        (pred_dir.parent / "w6_pilot_report.json").write_text(
            json.dumps({"stage": "W6_pilot", "auroc_gate_metric": 0.54, "gate_passed": False, "verdict": "PILOT_KILL"}) + "\n",
            encoding="utf-8",
        )


def test_w7_pipeline_end_to_end_and_determinism(tmp_path: Path):
    pred_dir = tmp_path / "predictions"
    _write_full_synthetic_pred_dir(pred_dir)

    out1 = tmp_path / "out_run1"
    out2 = tmp_path / "out_run2"

    for out_dir in (out1, out2):
        proc = subprocess.run(
            [
                sys.executable,
                str(W7_SCRIPT),
                "--pred-dir",
                str(pred_dir),
                "--out-dir",
                str(out_dir),
                "--n-resamples",
                "100",
                "--min-stratum-size",
                "10",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"w7 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected_artifacts = [
        "summary_p2.json",
        "table_main.md",
        "table_esl.md",
        "table_survival.md",
        "table_defenses.md",
        "manifest_p2.json",
        *EXPECTED_CSV_TABLES,
    ]
    for fname in expected_artifacts:
        p1 = out1 / fname
        p2 = out2 / fname
        assert p1.is_file(), f"missing {fname} in out1"
        assert p2.is_file(), f"missing {fname} in out2"
        # Byte-identical determinism across repeated runs (wall-clock-free)
        assert p1.read_bytes() == p2.read_bytes(), f"{fname} not byte-identical across runs"

    # Strict GFM validation on all 4 Markdown tables (zero unescaped |, zero $, zero %, consistent columns)
    for md_name in ("table_main.md", "table_esl.md", "table_survival.md", "table_defenses.md"):
        md_text = (out1 / md_name).read_text(encoding="utf-8")
        violations = validate_gfm_markdown(md_text)
        assert violations == [], f"{md_name} GFM violations: {violations}"

    # Verify all CSV tables parse cleanly with consistent column counts
    for csv_rel in EXPECTED_CSV_TABLES:
        with (out1 / csv_rel).open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        assert len(rows) >= 2, f"{csv_rel} should contain header + data rows"
        ncols = len(rows[0])
        assert all(len(r) == ncols for r in rows), f"{csv_rel} has inconsistent column counts"

    # Manifest SHA-256 verification (summary + inputs + md tables + csv tables + figures)
    assert verify_manifest(out1 / "manifest_p2.json") is True
    manifest = json.loads((out1 / "manifest_p2.json").read_text(encoding="utf-8"))
    assert manifest["summary_sha256"] == hashlib.sha256((out1 / "summary_p2.json").read_bytes()).hexdigest()
    for tname, expected_sha in manifest["tables"].items():
        assert hashlib.sha256((out1 / tname).read_bytes()).hexdigest() == expected_sha
    assert set(manifest["csv_tables"].keys()) == set(EXPECTED_CSV_TABLES)
    for cname, expected_sha in manifest["csv_tables"].items():
        assert hashlib.sha256((out1 / cname).read_bytes()).hexdigest() == expected_sha
    for iname, expected_sha in manifest["inputs"].items():
        assert hashlib.sha256((pred_dir / iname).read_bytes()).hexdigest() == expected_sha

    # Verify real Okabe-Ito PNG (300 DPI) + vector SVG figures if matplotlib is available
    if importlib.util.find_spec("matplotlib") is not None:
        assert manifest["figures_status"]["available"] is True
        assert set(manifest["figures"].keys()) == set(EXPECTED_FIGURE_FILES)
        for fname in EXPECTED_FIGURE_FILES:
            f1 = out1 / "figures" / fname
            f2 = out2 / "figures" / fname
            assert f1.is_file(), f"missing figure {fname}"
            raw1 = f1.read_bytes()
            assert raw1 == f2.read_bytes(), f"figure {fname} not byte-identical across runs"
            assert hashlib.sha256(raw1).hexdigest() == manifest["figures"][fname]
            if fname.endswith(".png"):
                assert raw1.startswith(b"\x89PNG\r\n\x1a\n")
                assert len(raw1) > 4096
            else:
                svg_txt = raw1.decode("utf-8")
                assert "<svg" in svg_txt and "</svg>" in svg_txt
                # Confirm colorblind-safe Okabe-Ito palette hex codes appear in rendered SVGs
                assert any(hx.lower() in svg_txt.lower() for hx in ("#0072b2", "#d55e00", "#009e73"))

    # Strict RFC 8259 JSON parse & re-serialize check
    summary = json.loads((out1 / "summary_p2.json").read_text(encoding="utf-8"))
    json.dumps(summary, allow_nan=False)

    # All 7 non-H4 archives loaded + H4 velocity loaded
    expected_runs = {
        "mbert_large_clean_fit_s42",
        "mbert_large_para_aug_s42",
        "deberta_large_clean_fit_s42",
        "kev_fitted_clean_fit_s42",
        "zs_surprisal",
        "ext_desklib",
        "ext_radar",
    }
    assert set(summary["runs"].keys()) == expected_runs
    assert summary["h4_velocity"]["available"] is True
    assert summary["h4_velocity"]["pilot_verdict"] == "PILOT_PASS"
    assert summary["defense_pareto_comparison"]["primary_run_id"] == "mbert_large_clean_fit_s42"
    assert summary["defense_pareto_comparison"]["para_aug_run_id"] == "mbert_large_para_aug_s42"

    # 1. ext_desklib RAID OOD contamination bar enforced
    assert summary["runs"]["ext_desklib"]["barred_from_raid_ood_claims"] is True
    assert "ext_desklib" in summary["contamination_guard"]["barred_runs"]
    assert "ext_desklib" not in summary["raid_ood_headlines"]
    assert "ext_desklib" not in summary["contamination_guard"]["raid_ood_headline_runs"]
    assert summary["runs"]["ext_desklib"]["h1_strata"]["eval_clean_ood"]["excluded_from_raid_ood_claims"] is True
    assert summary["runs"]["ext_desklib"]["h1_strata"]["eval_dipper_paraphrase"]["excluded_from_raid_ood_claims"] is True
    assert summary["runs"]["ext_desklib"]["h1_strata"]["mage_ood"]["allowed_ood_eval"] is True
    assert summary["runs"]["ext_desklib"]["h2_survival"]["allowed_ood_eval"] is True
    assert summary["runs"]["ext_desklib"]["h3_conformal"]["h3a_esl_fairness"]["allowed_ood_eval"] is True
    table_main_text = (out1 / "table_main.md").read_text(encoding="utf-8")
    assert "BARRED" in table_main_text

    # 2. Dual raw vs inference-NFKC Unicode audit present (P0-2)
    assert "mbert_large_clean_fit_s42" in summary["unicode_norm_audit"]
    ua_mbert = summary["runs"]["mbert_large_clean_fit_s42"]["unicode_norm_audit"]
    assert ua_mbert["available"] is True
    for att in ("homoglyph", "zero_width_space", "combined"):
        assert att in ua_mbert["by_attack"]
        rec = ua_mbert["by_attack"][att]
        assert rec["n_paired"] > 0
        assert "ece_db" in rec["raw"] and "ece_db" in rec["nfkc"]
        assert "ece_db" in rec["delta_nfkc_minus_raw"]
        assert "tpr_1pct" in rec["delta_nfkc_minus_raw"]

    # 3. H2 Survival: all 7 calibrators + Spearman rho + clean drift + monotonic abstention
    h2 = summary["runs"]["mbert_large_clean_fit_s42"]["h2_survival"]
    assert h2["available"] is True
    assert set(h2["by_calibrator"].keys()) == {
        "global_tscale",
        "platt",
        "dirichlet",
        "isotonic",
        "spline",
        "static_qats",
        "dqats",
    }
    assert h2["dose_transfer_spearman_rho"] > 0.4
    assert "clean_ece_drift" in h2
    assert isinstance(h2["monotonic_abstention_k12"], bool)
    assert set(h2["by_calibrator"]["dqats"]["by_dose_k"].keys()) == {"k0", "k1", "k2", "k3", "k4"}

    # 4. H3: All 5 nested ablations + P0-1 guard k_candidates=(4,6) + Negative Control + Mixed Streams + Mahalanobis
    h3 = summary["runs"]["mbert_large_clean_fit_s42"]["h3_conformal"]
    assert h3["p0_1_guard_config"]["k_candidates"] == [4, 6]
    expected_ablations = {
        "global_split",
        "length_mcp_2505_05084",
        "ss_mcp_h3a",
        "ps_wcp_h3b",
        "ss_wcp_full",
    }
    assert set(h3["h3a_esl_fairness"]["variants"].keys()) == expected_ablations
    neg_cohorts = h3["h3a_esl_fairness"]["variants"]["ss_mcp_h3a"]["neg_ctrl_cohorts"]
    assert set(neg_cohorts.keys()) == {"persuade_native", "native_locness", "raid_abstracts_poetry"}

    h3b = h3["h3b_shift_coverage"]
    assert set(h3b.keys()) == {"rate_100pct", "rate_30pct", "rate_10pct"}
    for skey in ("rate_100pct", "rate_30pct", "rate_10pct"):
        assert set(h3b[skey]["variants"].keys()) == expected_ablations
        assert h3b[skey]["mahalanobis_ood_aurc"] is not None
        assert "rel_aurc_vs_mahalanobis" in h3b[skey]["variants"]["ss_wcp_full"]

    # 5. All 7 gates (P2-F1..P2-F7) have structured verdicts + Holm-Bonferroni adjusted p-values
    gates = summary["gates"]
    assert set(gates.keys()) == {f"P2-F{i}" for i in range(1, 8)}
    for i in range(1, 8):
        g = gates[f"P2-F{i}"]
        assert g["status"] in {"pass", "fail", "kill"}, f"unexpected status for P2-F{i}: {g}"
        assert "hypothesis" in g and "reason" in g
    # A synthetic analysis has no receipt for the completed test suite.
    assert gates["P2-F7"]["status"] == "fail"
    assert gates["P2-F7"]["evidence"]["pytest_verified"] is False
    assert gates["P2-F7"]["evidence"]["pytest_returncode"] is None
    assert gates["P2-F4"]["evidence"]["p_comparator"] == "length_mcp_2505_05084"

    holm_gate = summary["holm_bonferroni"]["gate_family"]
    assert holm_gate["alpha"] == pytest.approx(0.05)
    assert set(holm_gate["adjusted_p"].keys()) >= {"P2-F1", "P2-F3", "P2-F4", "P2-F5", "P2-F6"}
    for k, raw_p in holm_gate["raw_p"].items():
        adj_p = holm_gate["adjusted_p"][k]
        assert 0.0 <= raw_p <= adj_p <= 1.0
        assert holm_gate["reject"][k] == (adj_p <= 0.05)

    holm_all = summary["holm_bonferroni"]["all_confirmatory"]["tests"]
    assert len(holm_all) >= 10
    for rec in holm_all.values():
        assert 0.0 <= rec["raw_p"] <= rec["adjusted_p"] <= 1.0


def test_p0_1_human_stratum_guard_prevents_mondrian_starvation():
    """Verify P0-1 guard enforces k_candidates=(4, 6) + min_human_stratum_size on calib_fit."""
    w7 = _load_w7_module()
    rng = np.random.default_rng(99)

    # 4 well-separated style clusters with 40 humans + 40 AI each (320 total)
    centers = np.array([[-5, -5], [-5, 5], [5, -5], [5, 5]], dtype=float)
    X_fit = np.vstack([rng.normal(c, 0.4, size=(80, 2)) for c in centers])
    y_fit = np.tile(np.array([0, 1]), 160)
    tok_fit = np.full(320, 150.0)

    # With min_human_stratum_size=25 -> k=4 satisfies guard (40 humans/stratum >= 25)
    cp_ok, info_ok = w7._fit_sswcp_guarded(
        use_style_mondrian=True,
        use_length_mcp=False,
        use_density_weights=False,
        X_style_fit=X_fit,
        y_fit=y_fit,
        X_shift_fit=None,
        X_shift_unlabeled=None,
        tok_lens_fit=tok_fit,
        k_candidates=(4, 6),
        min_stratum_size=25,
        min_human_stratum_size=25,
        seed=0,
    )
    assert info_ok["selected_k"] == 4
    assert info_ok["fallback_to_k1"] is False
    assert info_ok["min_human_fit_count"] >= 25

    # With production floor min_human_stratum_size=250 on small 160-human fixture -> clean fallback to k=1
    # so alpha=0.01 calibration on calib_conf (160 humans) stays finite instead of tau=+inf starvation!
    cp_fb, info_fb = w7._fit_sswcp_guarded(
        use_style_mondrian=True,
        use_length_mcp=False,
        use_density_weights=False,
        X_style_fit=X_fit,
        y_fit=y_fit,
        X_shift_fit=None,
        X_shift_unlabeled=None,
        tok_lens_fit=tok_fit,
        k_candidates=(4, 6),
        min_stratum_size=250,
        min_human_stratum_size=250,
        seed=0,
    )
    assert info_fb["selected_k"] == 1
    assert info_fb["fallback_to_k1"] is True

    probs_conf = np.clip(np.where(y_fit == 1, 0.9, 0.1) + rng.normal(0.0, 0.05, size=320), 0.01, 0.99)
    cp_fb.calibrate(
        probs_conf=probs_conf,
        y_conf=y_fit,
        X_style_conf=X_fit,
        alpha=0.01,
        class_conditional_human_alpha=0.01,
    )
    pred = cp_fb.predict(probs_eval=probs_conf[:20], X_style_eval=X_fit[:20])
    assert pred["unbounded_frac"] == 0.0


def test_generate_figures_graceful_skip_and_okabe_ito_dual_outputs(tmp_path: Path, monkeypatch):
    """Verify graceful skip when matplotlib absent AND full PNG+SVG Okabe-Ito generation."""
    w7 = _load_w7_module()
    pred_dir = tmp_path / "preds"
    _write_full_synthetic_pred_dir(pred_dir, include_para_aug=True, include_bge_cosine=True, h4_mode="pass")
    out_dir = tmp_path / "out"
    summary = w7.run_w7_pipeline(
        pred_dir=pred_dir,
        out_dir=out_dir,
        n_resamples=100,
        min_stratum_size=10,
        skip_figures=True,
    )

    # 1. Graceful skip when matplotlib is absent
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "matplotlib" else orig_find_spec(name, *a, **kw),
    )
    res_skip = w7.generate_figures(summary, out_dir / "figs_skip")
    assert res_skip["available"] is False
    assert res_skip["created"] == []

    # 2. Restore real matplotlib and verify all 4 canonical figures in PNG (300 DPI) + SVG
    monkeypatch.setattr(importlib.util, "find_spec", orig_find_spec)
    if orig_find_spec("matplotlib") is None:
        pytest.skip("matplotlib not installed in this interpreter")

    fig_dir = out_dir / "figs_real"
    res_ok = w7.generate_figures(summary, fig_dir)
    assert res_ok["available"] is True
    assert res_ok["dpi"] == 300
    assert res_ok["formats"] == ["png", "svg"]
    assert res_ok["created"] == EXPECTED_FIGURE_FILES
    for fname in EXPECTED_FIGURE_FILES:
        fpath = fig_dir / fname
        assert fpath.is_file()
        assert fpath.stat().st_size > 512


def test_h4_pilot_kill_and_partial_optional_series_graceful(tmp_path: Path):
    """Verify PILOT_KILL on H4 and missing optional series (para_aug, BGE cosine) degrade cleanly."""
    w7 = _load_w7_module()
    pred_dir = tmp_path / "preds_kill"
    _write_full_synthetic_pred_dir(
        pred_dir,
        include_para_aug=False,
        include_bge_cosine=False,
        h4_mode="kill",
    )
    out_dir = tmp_path / "out_kill"
    summary = w7.run_w7_pipeline(
        pred_dir=pred_dir,
        out_dir=out_dir,
        n_resamples=100,
        min_stratum_size=10,
        skip_figures=False,
    )

    assert summary["h4_velocity"]["available"] is False
    assert summary["h4_velocity"]["pilot_verdict"] == "PILOT_KILL"
    assert summary["gates"]["P2-F6"]["status"] == "kill"
    assert summary["gates"]["P2-F6"]["pilot_verdict"] == "PILOT_KILL"
    assert summary["defense_pareto_comparison"]["para_aug"] is None

    def_md = (out_dir / "table_defenses.md").read_text(encoding="utf-8")
    assert "PILOT_KILL" in def_md
    assert validate_gfm_markdown(def_md) == []

    h4_csv = (out_dir / "tables" / "table_h4_velocity.csv").read_text(encoding="utf-8")
    assert "PILOT_KILL" in h4_csv
    assert verify_manifest(out_dir / "manifest_p2.json") is True

    if importlib.util.find_spec("matplotlib") is not None:
        for fname in EXPECTED_FIGURE_FILES:
            assert (out_dir / "figures" / fname).is_file(), f"missing {fname} under PILOT_KILL"
        fig4_svg = (out_dir / "figures" / "fig4_kev_and_h4_diagnostics.svg").read_text(encoding="utf-8")
        assert "PILOT_KILL" in fig4_svg


def test_gfm_sanitizer_strips_pipes_dollars_percent_and_newlines():
    """Verify GFM sanitizer prevents raw |, $, %, and newline corruption in markdown tables."""
    dirty = "model|A $100 95%\nline2"
    clean = sanitize_gfm_cell(dirty)
    assert "\\|" in clean
    assert "$" not in clean
    assert "%" not in clean
    assert "\n" not in clean


def test_report_p2_strictly_pure_numpy_no_matplotlib():
    """Verify src/parsec/report_p2.py stays strictly pure NumPy + stdlib (no matplotlib)."""
    import ast

    src = (REPO_ROOT / "src" / "parsec" / "report_p2.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="report_p2.py")
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "matplotlib" not in imported
    assert "fit_temperature(" not in src
