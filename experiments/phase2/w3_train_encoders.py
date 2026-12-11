#!/usr/bin/env python3
"""Stage W3 — A100/H100 Encoder Fine-Tuning & Evaluation (ModernBERT-L & DeBERTa-v3-L).

Supports 2-burst resumable execution via ``--phase {train,eval,both}``:
  - ``mbert_large``: ``answerdotai/ModernBERT-large``, bf16, max_length=1024,
    dynamic length bucketing (length-sorted batches + DataCollatorWithPadding),
    AdamW, cosine schedule, 2 epochs.
  - ``deberta_large``: ``microsoft/deberta-v3-large``, bf16, max_length=512,
    optional gradient checkpointing, AdamW, cosine schedule, 2 epochs.
  - ``eval`` phase: runs batched inference across ALL splits
    (``calib_fit``, ``calib_conf``, ``eval``, ``calib_traj``, ``eval_traj``,
    ``esl``, ``mage``), extracts pooled hidden states, fits PCA-32 STRICTLY on
    ``calib_fit`` embeddings (pure NumPy SVD), projects all splits to float32
    PCA-32, saves a compact ``.npz`` archive under
    ``<out-dir>/predictions/<run_id>.npz``, and cleans up heavy checkpoints/raw
    embeddings so git/disk stay tiny.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import glob
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple


def ensure_protobuf_compat() -> None:
    """Fix Colab sentencepiece/protobuf mismatch (gencode 7.36.1 vs runtime 6.33.6)."""
    try:
        ver = importlib.metadata.version("protobuf")
        parts = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in ver.split(".")[:3])
        if parts < (7, 36, 1):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "protobuf>=7.36.1"])
    except Exception:
        pass

_ZW_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_RE = re.compile(r"[.!?]+")
_PUNCT_SET = set(".,;:!?\"'()[]{}-–—/\\")


def _compute_style_matrix(texts: Sequence[str]) -> np.ndarray:
    """Exact w1_data_spine observable style features for rows missing STYLE_COLS (e.g. W2 k=1..4)."""
    out = np.zeros((len(texts), 10), dtype=np.float32)
    for i, raw in enumerate(texts):
        s = str(raw or "")
        char_len = len(s)
        words = _WORD_RE.findall(s)
        word_len = len(words)
        approx_tok = max(1, int(round(word_len * 1.33))) if word_len else 0
        ttr = (len({w.lower() for w in words}) / float(word_len)) if word_len > 0 else 0.0
        sents = [seg.strip() for seg in _SENT_RE.split(s) if seg.strip()]
        if sents:
            sl = np.array([len(_WORD_RE.findall(seg)) for seg in sents], dtype=np.float64)
            mean_sl, std_sl = float(sl.mean()), float(sl.std(ddof=0))
        else:
            mean_sl, std_sl = float(word_len), 0.0
        denom = float(max(char_len, 1))
        out[i] = (
            float(char_len),
            float(word_len),
            float(approx_tok),
            float(ttr),
            mean_sl,
            std_sl,
            sum(1 for ch in s if ch in _PUNCT_SET) / denom,
            sum(1 for ch in s if ch.isupper()) / denom,
            sum(1 for ch in s if ch.isdigit()) / denom,
            sum(1 for ch in s if ord(ch) > 127) / denom,
        )
    return out


def normalize_unicode_eval(text: str) -> str:
    """Inference-only NFKC + zero-width strip (P0-2 arXiv:2610.00883 audit)."""
    return _ZW_RE.sub("", unicodedata.normalize("NFKC", str(text or "")))

import numpy as np
import pandas as pd

MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "mbert_large": {
        "hf_repo": "answerdotai/ModernBERT-large",
        "max_length": 1024,
        "train_batch": 16,
        "grad_accum": 2,
        "eval_batch": 64,
        "lr": 2e-5,
        "epochs": 2,
        "grad_checkpointing": False,
    },
    "deberta_large": {
        "hf_repo": "microsoft/deberta-v3-large",
        "max_length": 512,
        "train_batch": 16,
        "grad_accum": 2,
        "eval_batch": 64,
        "lr": 1.5e-5,
        "epochs": 2,
        "grad_checkpointing": True,
    },
}

STYLE_COLS = [
    "style_char_len",
    "style_word_len",
    "style_approx_token_len",
    "style_ttr",
    "style_mean_sent_len",
    "style_std_sent_len",
    "style_punct_ratio",
    "style_upper_ratio",
    "style_digit_ratio",
    "style_non_ascii_ratio",
]


def log(msg: str) -> None:
    print(f"[w3_enc] {msg}", flush=True)


def set_all_seeds(seed: int) -> None:
    import torch

    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_pca_numpy(x_calib: np.ndarray, n_components: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Fit exact PCA projection strictly on calib_fit embeddings (pure NumPy)."""
    x = np.asarray(x_calib, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    # Economy SVD on (N, D)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(n_components, vt.shape[0])
    components = vt[:k].T.astype(np.float32)  # (D, k)
    return mean.astype(np.float32), components


def apply_pca_numpy(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    proj = (np.asarray(x, dtype=np.float32) - mean) @ components
    if proj.shape[1] < 32:
        pad = np.zeros((proj.shape[0], 32 - proj.shape[1]), dtype=np.float32)
        proj = np.concatenate([proj, pad], axis=1)
    return proj.astype(np.float32)


def _length_bucketed_batches(
    texts: Sequence[str],
    batch_size: int,
    shuffle: bool,
    seed: int,
    mega_factor: int = 16,
) -> List[List[int]]:
    """Dynamic length bucketing to minimize padding waste (especially at max_length=1024)."""
    n = len(texts)
    lengths = np.array([len(str(t or "")) for t in texts], dtype=np.int32)
    rng = np.random.default_rng(seed)
    if not shuffle:
        order = np.argsort(lengths, kind="stable")
        return [order[i : i + batch_size].tolist() for i in range(0, n, batch_size)]

    # Shuffle globally, then sort inside mega-batches of size (mega_factor * batch_size)
    perm = rng.permutation(n)
    mega_size = batch_size * mega_factor
    batches: List[List[int]] = []
    for start in range(0, n, mega_size):
        chunk = perm[start : start + mega_size]
        chunk_sorted = chunk[np.argsort(lengths[chunk], kind="stable")]
        for i in range(0, len(chunk_sorted), batch_size):
            batches.append(chunk_sorted[i : i + batch_size].tolist())
    rng.shuffle(batches)
    return batches


def load_training_frame(data_dir: Path, traj_dir: Path, regime: str) -> pd.DataFrame:
    raid_df = pd.read_parquet(data_dir / "raid_p2_spine.parquet")
    fit_df = raid_df[raid_df["bucket"] == "fit"][["id", "source_id", "text", "y"]].copy()
    if regime == "para_aug":
        aug_files = sorted(glob.glob(str(traj_dir / "traj_qwen25_para_aug_k*.parquet")))
        if not aug_files:
            raise FileNotFoundError(
                f"para_aug regime requested, but no traj_qwen25_para_aug_k*.parquet found in {traj_dir}"
            )
        aug_parts = [pd.read_parquet(p)[["id", "source_id", "text", "y"]] for p in aug_files]
        aug_df = pd.concat(aug_parts, ignore_index=True)
        fit_df = pd.concat([fit_df, aug_df], ignore_index=True)
        log(f"para_aug combined fit rows: {len(fit_df):,} (clean + {len(aug_df):,} Qwen2.5 paraphrases)")
    else:
        log(f"clean_fit rows: {len(fit_df):,}")
    return fit_df.reset_index(drop=True)


def load_all_eval_frames(data_dir: Path, traj_dir: Path) -> pd.DataFrame:
    """Assemble standardized evaluation table across all Phase 2 splits."""
    raid_df = pd.read_parquet(data_dir / "raid_p2_spine.parquet")
    frames: List[pd.DataFrame] = []

    def _normalize_frame(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "doc_id": df["id"].astype(str),
                "source_id": df["source_id"].astype(str),
                "split_name": split_name,
                "domain": df["domain"].astype(str) if "domain" in df.columns else split_name,
                "attack": df["attack"].astype(str) if "attack" in df.columns else "none",
                "model": df["model"].astype(str) if "model" in df.columns else (
                    df["corpus"].astype(str) if "corpus" in df.columns else split_name
                ),
                "is_ood_generator": (
                    df["is_ood_generator"].astype(bool) if "is_ood_generator" in df.columns else False
                ),
                "dose_k": df["dose_k"].astype(np.int32) if "dose_k" in df.columns else np.int32(0),
                "paraphraser": df["paraphraser"].astype(str) if "paraphraser" in df.columns else "none",
                "esl_group": df["esl_group"].astype(str) if "esl_group" in df.columns else "",
                "edited": df["edited"].astype(np.int32) if "edited" in df.columns else np.int32(0),
                "y_true": df["y"].astype(np.int32),
                "text": df["text"].astype(str),
            }
        )
        if "cos_to_root" in df.columns:
            out["cos_to_root"] = df["cos_to_root"].astype(np.float32)
        elif split_name in ("calib_traj", "eval_traj") and (out["dose_k"] == 0).all():
            out["cos_to_root"] = np.float32(1.0)
        else:
            out["cos_to_root"] = np.float32(np.nan)
        missing_style = [col for col in STYLE_COLS if col not in df.columns]
        if missing_style:
            mat = _compute_style_matrix(out["text"].tolist())
            for ci, col in enumerate(STYLE_COLS):
                out[col] = df[col].astype(np.float32) if col in df.columns else mat[:, ci]
        else:
            for col in STYLE_COLS:
                out[col] = df[col].astype(np.float32)
        return out

    for b in ("calib_fit", "calib_conf", "eval"):
        frames.append(_normalize_frame(raid_df[raid_df["bucket"] == b], b))

    # P0-2 (arXiv:2610.00883): Inference-only Unicode-normalized copy of homoglyph & zero_width_space
    # (training ALWAYS uses raw text; this adds dual raw-vs-NFKC reporting on those two attacks).
    ev_uni = raid_df[
        (raid_df["bucket"] == "eval")
        & (raid_df["attack"].isin(["homoglyph", "zero_width_space"]))
    ].copy()
    if len(ev_uni) > 0:
        ev_uni["text"] = [normalize_unicode_eval(t) for t in ev_uni["text"].tolist()]
        ev_uni["id"] = ev_uni["id"].astype(str) + "_nfkc"
        frames.append(_normalize_frame(ev_uni, "eval_unicode_norm"))

    esl_path = data_dir / "esl_p2_spine.parquet"
    if esl_path.is_file():
        frames.append(_normalize_frame(pd.read_parquet(esl_path), "esl"))

    mage_path = data_dir / "mage_10k.parquet"
    if mage_path.is_file():
        frames.append(_normalize_frame(pd.read_parquet(mage_path), "mage"))

    # Recursive trajectories (k=0 roots + k=1..4 paraphrases)
    for sp_name, root_name, glob_pat in [
        ("calib_traj", "calib_traj_roots.parquet", "traj_qwen25_calib_traj_k*.parquet"),
        ("eval_traj", "eval_traj_roots.parquet", "traj_*_eval_traj_k*.parquet"),
    ]:
        rp = data_dir / root_name
        if rp.is_file():
            rdf = pd.read_parquet(rp).copy()
            rdf["dose_k"] = 0
            rdf["paraphraser"] = "root"
            frames.append(_normalize_frame(rdf, sp_name))
        for tp in sorted(glob.glob(str(traj_dir / glob_pat))):
            frames.append(_normalize_frame(pd.read_parquet(tp), sp_name))

    full = pd.concat(frames, ignore_index=True)
    log(
        f"Loaded total eval docs={len(full):,} by split="
        f"{full['split_name'].value_counts().to_dict()}"
    )
    return full


def train_encoder(
    model_key: str,
    regime: str,
    seed: int,
    data_dir: Path,
    traj_dir: Path,
    ckpt_dir: Path,
    epochs_override: Optional[int] = None,
    max_train_minutes: float = 20.0,
) -> Path:
    ensure_protobuf_compat()
    import torch
    import torch.nn.functional as F
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    cfg = MODEL_CONFIGS[model_key]
    repo = cfg["hf_repo"]
    max_len = int(cfg["max_length"])
    bs = int(cfg["train_batch"])
    grad_accum = int(cfg["grad_accum"])
    lr = float(cfg["lr"])
    epochs = int(epochs_override or cfg["epochs"])

    set_all_seeds(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fit_df = load_training_frame(data_dir, traj_dir, regime)
    texts = fit_df["text"].astype(str).tolist()
    labels = fit_df["y"].astype(np.int64).to_numpy()

    major = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 8
    # DeBERTa-v3-large disentangled attention overflows fp16 on sm<8 (T4); use fp32 on T4, bf16 on sm>=8.
    use_fp32_deberta = device == "cuda" and major < 8 and model_key == "deberta_large"
    amp_dtype = (
        torch.bfloat16
        if (device == "cuda" and major >= 8)
        else (torch.float32 if use_fp32_deberta else (torch.float16 if device == "cuda" else torch.float32))
    )
    # VRAM & arch-adaptive batch/seq sizing: max speed on H100/G4/A100; safe SDPA on T4 (sm_75)
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 60.0:
            bs = 32
            grad_accum = 1
        elif vram_gb >= 35.0:
            bs = 24
            grad_accum = 2
        elif use_fp32_deberta:
            max_len = min(max_len, 512)
            bs = 8
            grad_accum = 4
        elif major < 8:
            max_len = min(max_len, 512)
            bs = 16
            grad_accum = 2
        elif vram_gb < 20.0:
            bs = min(bs, 8)
            grad_accum = max(grad_accum, 4)

    tok = AutoTokenizer.from_pretrained(str(ckpt_dir) if (ckpt_dir / "config.json").is_file() else repo)
    load_src = str(ckpt_dir) if (ckpt_dir / "config.json").is_file() else repo
    if load_src != repo:
        log(f"[{model_key}/{regime}/s{seed}] Resuming existing checkpoint from {ckpt_dir}")
    model = AutoModelForSequenceClassification.from_pretrained(
        load_src,
        num_labels=2,
        dtype=(torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32),
    )
    if (cfg["grad_checkpointing"] or (device == "cuda" and amp_dtype == torch.float16)) and hasattr(
        model, "gradient_checkpointing_enable"
    ):
        model.gradient_checkpointing_enable()
    model.to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))

    steps_per_epoch = math.ceil(len(texts) / (bs * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(1, int(0.06 * total_steps)), num_training_steps=total_steps
    )

    # P0-1: Inverse-frequency class weighting so controlled 1:2 human:AI split stays prior-balanced
    n_neg = max(1, int((labels == 0).sum()))
    n_pos = max(1, int((labels == 1).sum()))
    n_tot = n_neg + n_pos
    class_weights = torch.tensor(
        [n_tot / (2.0 * n_neg), n_tot / (2.0 * n_pos)], dtype=torch.float32, device=device
    )
    log(
        f"[{model_key}/{regime}/s{seed}] fit n_neg={n_neg} n_pos={n_pos} "
        f"class_weights={[round(float(x), 4) for x in class_weights.tolist()]}"
    )

    t0 = time.time()
    max_train_sec = max(60.0, float(max_train_minutes) * 60.0)
    time_budget_hit = False
    model.train()
    for ep in range(epochs):
        if time_budget_hit:
            break
        ep_t0 = time.time()
        batches = _length_bucketed_batches(texts, bs, shuffle=True, seed=seed + ep)
        opt.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        for step_idx, b_idx in enumerate(batches, start=1):
            b_texts = [texts[i] for i in b_idx]
            enc = tok(
                b_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            y_t = torch.tensor(labels[b_idx], dtype=torch.long, device=device)
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(**enc).logits.float()
                    loss = F.cross_entropy(logits, y_t, weight=class_weights) / grad_accum
            else:
                logits = model(**enc).logits.float()
                loss = F.cross_entropy(logits, y_t, weight=class_weights) / grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().cpu().item()) * grad_accum
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if step_idx % 100 == 0:
                log(
                    f"[{model_key}/{regime}/s{seed}] ep={ep + 1}/{epochs} "
                    f"step={step_idx}/{len(batches)} loss={running_loss / n_batches:.4f} "
                    f"elapsed={time.time() - t0:.0f}s"
                )
            if (time.time() - t0) >= max_train_sec:
                log(
                    f"[{model_key}/{regime}/s{seed}] Reached {max_train_minutes:.1f}m train guard "
                    f"at ep={ep + 1} step={step_idx}/{len(batches)}; saving checkpoint for eval."
                )
                time_budget_hit = True
                break
        log(
            f"[{model_key}/{regime}/s{seed}] epoch {ep + 1} done in "
            f"{time.time() - ep_t0:.1f}s mean_loss={running_loss / max(n_batches, 1):.4f}"
        )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Save sharded in half/bf16 (<80MB shards) when keeping checkpoints so Colab API sync stays fast & reliable
    save_model = model
    if device == "cuda" and amp_dtype == torch.float16:
        save_model = model.half()
    elif device == "cuda" and amp_dtype == torch.float32:
        save_model = model.to(torch.bfloat16)
    save_model.save_pretrained(str(ckpt_dir), max_shard_size="80MB", safe_serialization=True)
    tok.save_pretrained(str(ckpt_dir))
    log(f"Saved checkpoint -> {ckpt_dir} (total train {time.time() - t0:.1f}s)")

    del model, opt, sched
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_dir


def eval_encoder(
    model_key: str,
    regime: str,
    seed: int,
    data_dir: Path,
    traj_dir: Path,
    ckpt_dir: Path,
    out_dir: Path,
    delete_ckpt_after: bool = True,
    max_eval_minutes: float = 42.0,
) -> Optional[Path]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cfg = MODEL_CONFIGS[model_key]
    max_len = int(cfg["max_length"])
    bs = int(cfg["eval_batch"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    eval_df = load_all_eval_frames(data_dir, traj_dir)
    texts = eval_df["text"].astype(str).tolist()
    n = len(texts)

    major = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 8
    amp_dtype = (
        torch.bfloat16
        if (device == "cuda" and major >= 8)
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 60.0:
            bs = 128
        elif vram_gb >= 35.0:
            bs = 96
        elif major < 8:
            max_len = min(max_len, 512)
            bs = 64 if model_key == "mbert_large" else 32
        elif vram_gb < 20.0:
            bs = min(bs, 32)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
    # Keep fp32 master weights under fp16 autocast on sm<8 (prevents DeBERTa-v3 fp16 NaNs)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt_dir),
        dtype=(torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32),
    ).to(device)
    model.eval()

    run_id = f"{model_key}_{regime}_s{seed}"
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = pred_dir / f"_partial_{run_id}"
    partial_path = partial_dir / "partial.npz"

    def _run_batch(b_idx: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        b_texts = [texts[i] for i in b_idx]
        enc = tok(
            b_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(**enc, output_hidden_states=True)
            lg = out.logits.float()
            if not torch.isfinite(lg).all():
                # fp16 overflow guard (DeBERTa disentangled attention on T4) -> retry in fp32
                out = model(**enc, output_hidden_states=True)
                lg = out.logits.float()
        else:
            out = model(**enc, output_hidden_states=True)
            lg = out.logits.float()
        # Scalar binary AI logit: z_1 - z_0 so sigmoid(z) == softmax(logits)[:, 1]
        z_bin = (lg[:, 1] - lg[:, 0]).cpu().numpy()
        last_h = out.hidden_states[-1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = ((last_h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).cpu().numpy()
        return z_bin, pooled

    # Evaluate calib_fit FIRST so PCA-32 is fit strictly on calib_fit and streamed (12MB vs 390MB)
    calib_mask = (eval_df["split_name"] == "calib_fit").to_numpy()
    assert calib_mask.any(), "calib_fit rows missing for PCA-32 fit"
    calib_indices = np.flatnonzero(calib_mask)
    rest_indices = np.flatnonzero(~calib_mask)
    # Deterministic length-sorted ordering within calib_fit and remaining splits
    lengths = np.array([len(t) for t in texts], dtype=np.int32)
    calib_order = calib_indices[np.argsort(lengths[calib_indices], kind="stable")]
    rest_order = rest_indices[np.argsort(lengths[rest_indices], kind="stable")]

    t0 = time.time()
    logits_out = np.zeros(n, dtype=np.float32)
    pca32 = np.zeros((n, 32), dtype=np.float32)
    pca_mean: Optional[np.ndarray] = None
    pca_comp: Optional[np.ndarray] = None
    start_rest = 0

    if partial_path.is_file():
        prev = np.load(partial_path)
        if int(prev["n"]) == n:
            logits_out = prev["logits_out"].astype(np.float32)
            pca32 = prev["pca32"].astype(np.float32)
            pca_mean = prev["pca_mean"].astype(np.float32)
            pca_comp = prev["pca_comp"].astype(np.float32)
            start_rest = int(prev["next_rest"])
            log(f"[{run_id}] Resumed eval from rest offset {start_rest:,}/{len(rest_order):,}")

    with torch.no_grad():
        if pca_mean is None or pca_comp is None:
            hidden_size = int(getattr(model.config, "hidden_size", 1024))
            calib_embs = np.zeros((len(calib_order), hidden_size), dtype=np.float32)
            for pos in range(0, len(calib_order), bs):
                b_idx = calib_order[pos : pos + bs].tolist()
                z_bin, pooled = _run_batch(b_idx)
                logits_out[b_idx] = z_bin
                calib_embs[pos : pos + len(b_idx)] = pooled
            pca_mean, pca_comp = fit_pca_numpy(calib_embs, n_components=32)
            pca32[calib_order] = apply_pca_numpy(calib_embs, pca_mean, pca_comp)
            del calib_embs
            log(f"[{run_id}] calib_fit PCA-32 fit done ({len(calib_order):,} docs, {time.time() - t0:.1f}s)")

        done = len(calib_order) + start_rest
        for pos in range(start_rest, len(rest_order), bs):
            b_idx = rest_order[pos : pos + bs].tolist()
            z_bin, pooled = _run_batch(b_idx)
            logits_out[b_idx] = z_bin
            pca32[b_idx] = apply_pca_numpy(pooled, pca_mean, pca_comp)
            done += len(b_idx)
            if done % 10000 < bs:
                log(f"[{model_key}/{regime}/s{seed}] eval {done:,}/{n:,} ({time.time() - t0:.1f}s)")
            if (time.time() - t0) >= max_eval_minutes * 60.0 and (pos + bs) < len(rest_order):
                partial_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    partial_path,
                    n=n,
                    next_rest=pos + bs,
                    logits_out=logits_out,
                    pca32=pca32,
                    pca_mean=pca_mean,
                    pca_comp=pca_comp,
                )
                log(f"[{run_id}] Clean eval wall-clock pause at {done:,}/{n:,} ({time.time() - t0:.1f}s)")
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return None

    if partial_dir.is_dir():
        shutil.rmtree(partial_dir, ignore_errors=True)
    npz_path = pred_dir / f"{run_id}.npz"

    meta = {
        "run_id": run_id,
        "model_key": model_key,
        "hf_repo": cfg["hf_repo"],
        "regime": regime,
        "seed": seed,
        "max_length": max_len,
        "trained_on_raid": True,
        "barred_from_raid_ood_claims": False,
        "pca_fit_split": "calib_fit",
        "n_docs": int(n),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    np.savez_compressed(
        npz_path,
        doc_ids=eval_df["doc_id"].to_numpy(dtype=str),
        source_ids=eval_df["source_id"].to_numpy(dtype=str),
        split_names=eval_df["split_name"].to_numpy(dtype=str),
        domains=eval_df["domain"].to_numpy(dtype=str),
        attacks=eval_df["attack"].to_numpy(dtype=str),
        models=eval_df["model"].to_numpy(dtype=str),
        is_ood_generator=eval_df["is_ood_generator"].to_numpy(dtype=bool),
        dose_k=eval_df["dose_k"].to_numpy(dtype=np.int32),
        paraphraser=eval_df["paraphraser"].to_numpy(dtype=str),
        esl_group=eval_df["esl_group"].to_numpy(dtype=str),
        edited=eval_df["edited"].to_numpy(dtype=np.int32),
        y_true=eval_df["y_true"].to_numpy(dtype=np.int32),
        logits=logits_out,
        pca32=pca32,
        style_features=eval_df[STYLE_COLS].to_numpy(dtype=np.float32),
        cos_to_root=eval_df["cos_to_root"].to_numpy(dtype=np.float32),
        metadata_json=np.array(json.dumps(meta, sort_keys=True)),
    )
    sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()[:16]
    size_mb = npz_path.stat().st_size / (1024**2)
    log(f"Archived {npz_path} ({size_mb:.2f} MB, sha256={sha})")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if delete_ckpt_after and ckpt_dir.is_dir():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        log(f"Deleted heavy checkpoint dir {ckpt_dir} to keep disk footprint minimal.")
    return npz_path


def main() -> int:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W3 Encoder Trainer/Evaluator.")
    ap.add_argument("--model", choices=["mbert_large", "deberta_large"], required=True)
    ap.add_argument("--regime", choices=["clean_fit", "para_aug"], required=True)
    ap.add_argument("--seed", type=int, choices=[42, 1337, 2026], required=True)
    ap.add_argument("--phase", choices=["train", "eval", "both", "auto"], default="both")
    ap.add_argument("--data-dir", default="/content/parsec_work/data")
    ap.add_argument("--traj-dir", default="/content/parsec_work/trajectories")
    ap.add_argument("--out-dir", default="/content/parsec_work/out")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train-minutes", type=float, default=20.0)
    ap.add_argument("--keep-ckpt", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    traj_dir = Path(args.traj_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints" / f"{args.model}_{args.regime}_s{args.seed}"

    phase = args.phase
    if phase == "auto":
        import torch

        major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
        phase = "both" if major >= 8 else "train"
        log(f"[auto] detected CUDA major={major}; selecting phase={phase}")

    if phase in ("train", "both"):
        train_encoder(
            model_key=args.model,
            regime=args.regime,
            seed=args.seed,
            data_dir=data_dir,
            traj_dir=traj_dir,
            ckpt_dir=ckpt_dir,
            epochs_override=args.epochs,
            max_train_minutes=args.max_train_minutes,
        )
    if phase in ("eval", "both"):
        eval_encoder(
            model_key=args.model,
            regime=args.regime,
            seed=args.seed,
            data_dir=data_dir,
            traj_dir=traj_dir,
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
            delete_ckpt_after=not args.keep_ckpt,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
