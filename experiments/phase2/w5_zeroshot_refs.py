#!/usr/bin/env python3
"""Stage W5 — L4 Zero-Shot Surprisal (DivEye + Binoculars) & External References.

CLI targets: ``--target {zs_surprisal,ext_desklib,ext_radar,all}``
  1. ``zs_surprisal``: ``Qwen/Qwen2.5-1.5B`` (base performer) +
     ``Qwen/Qwen2.5-1.5B-Instruct`` (observer). Verifies exact tokenizer
     ``sha256[:16] == c0382117ea329cdf``, tokenizes once (``max_length=1024``),
     computes per-document DivEye surprisal-rhythm features (mean, std, skew,
     kurtosis, lag1-autocorr, diff-mean, diff-std, entropy-smoothness, ppl,
     x_ppl) AND Binoculars score (``ppl / x_ppl``) for ALL splits.
  2. ``ext_desklib``: Custom ``DesklibAIDetectionModel`` mean-pooling loader for
     ``desklib/ai-text-detector-v1.01``. Explicitly tagged
     ``trained_on_raid: true`` and ``barred_from_raid_ood_claims: true`` in
     metadata so ``report_p2`` enforces the contamination guard.
  3. ``ext_radar``: ``TrustSafeAI/RADAR-Vicuna-7B`` (``max_length=512``) with
     mandatory inverted-label fix: ``z_ai = logits[:, 0] - logits[:, 1]``, so
     ``sigmoid(z_ai) == softmax(logits, dim=-1)[:, 0] == P(AI)``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import glob
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EXPECTED_QWEN25_SHA16 = "c0382117ea329cdf"
DIVEYE_FEATURE_NAMES = [
    "surp_mean",
    "surp_std",
    "surp_skew",
    "surp_kurtosis",
    "surp_lag1_autocorr",
    "surp_diff_mean",
    "surp_diff_std",
    "entropy_smoothness",
    "log_ppl_base",
    "log_xppl_inst",
]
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
    print(f"[w5_refs] {msg}", flush=True)


def _clear_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def _normalize_unicode_eval(text: str) -> str:
    return _ZW_RE.sub("", unicodedata.normalize("NFKC", str(text or "")))


def _load_eval_df(data_dir: Path, traj_dir: Path) -> pd.DataFrame:
    """Self-contained evaluation frame loader (no sibling-script import dependency on Colab)."""
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        from w3_train_encoders import load_all_eval_frames

        return load_all_eval_frames(data_dir, traj_dir)
    except ImportError:
        pass

    raid_df = pd.read_parquet(data_dir / "raid_p2_spine.parquet")
    frames: List[pd.DataFrame] = []

    def _norm(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "doc_id": df["id"].astype(str),
                "source_id": df["source_id"].astype(str),
                "split_name": split_name,
                "domain": df["domain"].astype(str) if "domain" in df.columns else split_name,
                "attack": df["attack"].astype(str) if "attack" in df.columns else "none",
                "model": df["model"].astype(str)
                if "model" in df.columns
                else (df["corpus"].astype(str) if "corpus" in df.columns else split_name),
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
        frames.append(_norm(raid_df[raid_df["bucket"] == b], b))

    ev_uni = raid_df[
        (raid_df["bucket"] == "eval") & (raid_df["attack"].isin(["homoglyph", "zero_width_space"]))
    ].copy()
    if len(ev_uni) > 0:
        ev_uni["text"] = [_normalize_unicode_eval(t) for t in ev_uni["text"].tolist()]
        ev_uni["id"] = ev_uni["id"].astype(str) + "_nfkc"
        frames.append(_norm(ev_uni, "eval_unicode_norm"))

    esl_path = data_dir / "esl_p2_spine.parquet"
    if esl_path.is_file():
        frames.append(_norm(pd.read_parquet(esl_path), "esl"))

    mage_path = data_dir / "mage_10k.parquet"
    if mage_path.is_file():
        frames.append(_norm(pd.read_parquet(mage_path), "mage"))

    for sp_name, root_name, glob_pat in [
        ("calib_traj", "calib_traj_roots.parquet", "traj_qwen25_calib_traj_k*.parquet"),
        ("eval_traj", "eval_traj_roots.parquet", "traj_*_eval_traj_k*.parquet"),
    ]:
        rp = data_dir / root_name
        if rp.is_file():
            rdf = pd.read_parquet(rp).copy()
            rdf["dose_k"] = 0
            rdf["paraphraser"] = "root"
            frames.append(_norm(rdf, sp_name))
        for tp in sorted(glob.glob(str(traj_dir / glob_pat))):
            frames.append(_norm(pd.read_parquet(tp), sp_name))

    full = pd.concat(frames, ignore_index=True)
    log(f"Loaded total eval docs={len(full):,} by split={full['split_name'].value_counts().to_dict()}")
    return full


def _load_desklib_inline(repo: str = "desklib/ai-text-detector-v1.01", device: str = "cuda"):
    """Self-contained DesklibAIDetectionModel mean-pooling loader (no w0_smoke_gate import needed)."""
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    class DesklibAIDetectionModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)

        def forward(self, input_ids, attention_mask=None, labels=None):
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs[0]
            if attention_mask is None:
                pooled = last_hidden_state.mean(dim=1)
            else:
                mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
                sum_emb = torch.sum(last_hidden_state * mask_exp, dim=1)
                sum_mask = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
                pooled = sum_emb / sum_mask
            logits = self.classifier(pooled)
            return {"logits": logits, "pooled": pooled}

    config = AutoConfig.from_pretrained(repo)
    model = DesklibAIDetectionModel(config)
    st_path = hf_hub_download(repo, "model.safetensors")
    sd = load_file(st_path)
    missing, _ = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if "position_ids" not in k]
    if bad_missing:
        raise RuntimeError(f"Desklib missing critical keys: {bad_missing[:10]}")
    return model.to(device).eval()


def _save_standard_npz(
    npz_path: Path,
    eval_df: pd.DataFrame,
    logits: np.ndarray,
    meta: Dict[str, Any],
    extra: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "doc_ids": eval_df["doc_id"].to_numpy(dtype=str),
        "source_ids": eval_df["source_id"].to_numpy(dtype=str),
        "split_names": eval_df["split_name"].to_numpy(dtype=str),
        "domains": eval_df["domain"].to_numpy(dtype=str),
        "attacks": eval_df["attack"].to_numpy(dtype=str),
        "models": eval_df["model"].to_numpy(dtype=str),
        "is_ood_generator": eval_df["is_ood_generator"].to_numpy(dtype=bool),
        "dose_k": eval_df["dose_k"].to_numpy(dtype=np.int32),
        "paraphraser": eval_df["paraphraser"].to_numpy(dtype=str),
        "esl_group": eval_df["esl_group"].to_numpy(dtype=str),
        "edited": eval_df["edited"].to_numpy(dtype=np.int32),
        "y_true": eval_df["y_true"].to_numpy(dtype=np.int32),
        "logits": np.asarray(logits, dtype=np.float32),
        "style_features": eval_df[STYLE_COLS].to_numpy(dtype=np.float32),
        "cos_to_root": eval_df["cos_to_root"].to_numpy(dtype=np.float32),
        "metadata_json": np.array(json.dumps(meta, sort_keys=True)),
    }
    if extra:
        payload.update(extra)
    np.savez_compressed(npz_path, **payload)
    sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()[:16]
    log(f"Archived {npz_path} ({npz_path.stat().st_size / (1024**2):.2f} MB, sha256={sha})")
    return npz_path


def _diveye_stats_from_surprisals(
    surp: np.ndarray, ent: np.ndarray, xppl_tokens: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Compute 10 DivEye surprisal-rhythm features + Binoculars ratio (ppl / x_ppl)."""
    if surp.size < 3:
        m = float(surp.mean()) if surp.size else 0.0
        xp = float(xppl_tokens.mean()) if xppl_tokens.size else max(m, 1e-6)
        feats = np.array([m, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, m, xp], dtype=np.float32)
        return feats, float(m / max(xp, 1e-6))

    s = surp.astype(np.float64)
    mean = float(s.mean())
    std = float(s.std(ddof=0))
    if std > 1e-8:
        z = (s - mean) / std
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4) - 3.0)
    else:
        skew, kurt = 0.0, 0.0

    # Lag-1 autocorrelation
    s0, s1 = s[:-1] - mean, s[1:] - mean
    denom = float(np.sqrt(np.sum(s0**2) * np.sum(s1**2)))
    lag1 = float(np.sum(s0 * s1) / denom) if denom > 1e-12 else 0.0

    diffs = np.abs(np.diff(s))
    diff_mean = float(diffs.mean())
    diff_std = float(diffs.std(ddof=0))

    # Entropy smoothness: mean absolute token-to-token entropy delta
    ent_smooth = float(np.mean(np.abs(np.diff(ent.astype(np.float64))))) if ent.size >= 2 else 0.0

    log_ppl = mean
    log_xppl = float(xppl_tokens.astype(np.float64).mean())
    # Binoculars ratio in log-perplexity / cross-perplexity space: ppl / x_ppl
    binoc_ratio = float(log_ppl / max(log_xppl, 1e-6))
    feats = np.array(
        [mean, std, skew, kurt, lag1, diff_mean, diff_std, ent_smooth, log_ppl, log_xppl],
        dtype=np.float32,
    )
    return feats, binoc_ratio


def run_zs_surprisal(
    eval_df: pd.DataFrame, out_dir: Path, batch_size: int = 8, max_length: int = 1024, max_minutes: float = 24.0
) -> Optional[Path]:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_repo = "Qwen/Qwen2.5-1.5B"
    inst_repo = "Qwen/Qwen2.5-1.5B-Instruct"

    # Strict tokenizer SHA-256[:16] match check
    b_sha = hashlib.sha256(Path(hf_hub_download(base_repo, "tokenizer.json")).read_bytes()).hexdigest()[:16]
    i_sha = hashlib.sha256(Path(hf_hub_download(inst_repo, "tokenizer.json")).read_bytes()).hexdigest()[:16]
    assert b_sha == i_sha == EXPECTED_QWEN25_SHA16, (
        f"Tokenizer hash mismatch: base={b_sha}, inst={i_sha}, expected={EXPECTED_QWEN25_SHA16}"
    )
    log(f"Verified Qwen2.5-1.5B base+instruct tokenizer sha256[:16] == {b_sha}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(base_repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    base_model = AutoModelForCausalLM.from_pretrained(base_repo, dtype=dtype).to(device).eval()
    inst_model = AutoModelForCausalLM.from_pretrained(inst_repo, dtype=dtype).to(device).eval()

    texts = eval_df["text"].astype(str).tolist()
    n = len(texts)
    lengths = np.array([len(t) for t in texts], dtype=np.int32)
    order = np.argsort(lengths, kind="stable")

    ckpt_dir = out_dir / "predictions" / "_partial_zs_surprisal"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    partial_path = ckpt_dir / "zs_partial.npz"
    load_path = partial_path if partial_path.is_file() else (out_dir / "predictions" / "_partial_zs" / "zs_partial.npz")
    start_i = 0
    if load_path.is_file():
        prev = np.load(load_path)
        if int(prev["n"]) == n:
            diveye_feats = prev["diveye_feats"].astype(np.float32)
            binoc_scores = prev["binoc_scores"].astype(np.float32)
            start_i = int(prev["next_i"])
            log(f"[zs_surprisal] Resuming from index {start_i:,}/{n:,}")
        else:
            diveye_feats = np.zeros((n, len(DIVEYE_FEATURE_NAMES)), dtype=np.float32)
            binoc_scores = np.zeros(n, dtype=np.float32)
    else:
        diveye_feats = np.zeros((n, len(DIVEYE_FEATURE_NAMES)), dtype=np.float32)
        binoc_scores = np.zeros(n, dtype=np.float32)

    if device == "cuda":
        major = torch.cuda.get_device_capability(0)[0]
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 60.0:
            batch_size = 16
        elif vram_gb >= 35.0:
            batch_size = 12
        elif vram_gb >= 20.0:
            batch_size = 8
        else:
            max_length = min(max_length, 512)
            batch_size = 4

    t0 = time.time()
    done = start_i

    def _score_subbatch(sub_idx: List[int]) -> None:
        try:
            b_texts = [texts[j] for j in sub_idx]
            enc = tok(
                b_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            ids = enc["input_ids"]
            mask = enc["attention_mask"]

            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=dtype):
                    lg_base = base_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                    lg_inst = inst_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            else:
                lg_base = base_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                lg_inst = inst_model(input_ids=ids, attention_mask=mask, use_cache=False).logits

            # Compute vocab=151,936 float32 softmax per-row to keep peak VRAM < 1 GB (vs 25-50 GB!)
            shift_ids = ids[:, 1:]
            shift_mask = mask[:, 1:].bool()
            for row_i, doc_pos in enumerate(sub_idx):
                valid = shift_mask[row_i]
                if not valid.any():
                    feats, b_ratio = _diveye_stats_from_surprisals(
                        np.empty(0, dtype=np.float32),
                        np.empty(0, dtype=np.float32),
                        np.empty(0, dtype=np.float32),
                    )
                else:
                    lp_b = F.log_softmax(lg_base[row_i, :-1][valid].float(), dim=-1)
                    p_b = lp_b.exp()
                    v_ids = shift_ids[row_i][valid]
                    tok_surp = -lp_b.gather(-1, v_ids.unsqueeze(-1)).squeeze(-1)
                    tok_ent = -(p_b * lp_b).sum(dim=-1)
                    del lp_b
                    lp_i = F.log_softmax(lg_inst[row_i, :-1][valid].float(), dim=-1)
                    tok_xent = -(p_b * lp_i).sum(dim=-1)
                    del p_b, lp_i
                    feats, b_ratio = _diveye_stats_from_surprisals(
                        tok_surp.cpu().numpy(), tok_ent.cpu().numpy(), tok_xent.cpu().numpy()
                    )
                diveye_feats[doc_pos] = feats
                binoc_scores[doc_pos] = b_ratio
            del lg_base, lg_inst, enc, ids, mask
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            if len(sub_idx) <= 1:
                raise
            mid = len(sub_idx) // 2
            log(f"[zs_surprisal] CUDA OOM on batch={len(sub_idx)}; splitting into {mid}+{len(sub_idx)-mid}")
            _score_subbatch(sub_idx[:mid])
            _score_subbatch(sub_idx[mid:])

    with torch.no_grad():
        for i in range(start_i, n, batch_size):
            b_idx = order[i : i + batch_size].tolist()
            _score_subbatch(b_idx)

            done += len(b_idx)
            if done % 2000 < batch_size:
                log(f"[zs_surprisal] processed {done:,}/{n:,} ({time.time() - t0:.1f}s)")
            if done % 2500 < batch_size:
                np.savez(partial_path, n=n, next_i=i + batch_size, diveye_feats=diveye_feats, binoc_scores=binoc_scores)
            if (time.time() - t0) >= max_minutes * 60.0 and (i + batch_size) < n:
                np.savez(partial_path, n=n, next_i=i + batch_size, diveye_feats=diveye_feats, binoc_scores=binoc_scores)
                log(f"[zs_surprisal] Clean wall-clock pause at {done:,}/{n:,} ({time.time() - t0:.1f}s) for sync-down.")
                del base_model, inst_model
                _clear_cuda()
                return None

    # Lower Binoculars ratio => more AI-like; invert & center around standard ~0.90 threshold for logit orientation
    zs_logits = -(binoc_scores - 0.90) * 10.0

    del base_model, inst_model
    _clear_cuda()
    import shutil
    shutil.rmtree(ckpt_dir, ignore_errors=True)

    meta = {
        "run_id": "zs_surprisal",
        "model_key": "zs_surprisal",
        "base_hf_repo": base_repo,
        "instruct_hf_repo": inst_repo,
        "tokenizer_sha256_prefix16": b_sha,
        "diveye_feature_names": DIVEYE_FEATURE_NAMES,
        "trained_on_raid": False,
        "barred_from_raid_ood_claims": False,
        "n_docs": int(n),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return _save_standard_npz(
        out_dir / "predictions" / "zs_surprisal.npz",
        eval_df,
        zs_logits,
        meta,
        extra={"diveye_features": diveye_feats, "binoculars_score": binoc_scores},
    )


def run_ext_desklib(
    eval_df: pd.DataFrame, out_dir: Path, batch_size: int = 64, max_length: int = 768, max_minutes: float = 24.0
) -> Optional[Path]:
    import subprocess
    import importlib.metadata
    try:
        ver = importlib.metadata.version("protobuf")
        parts = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in ver.split(".")[:3])
        if parts < (7, 36, 1):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "protobuf>=7.36.1"])
    except Exception:
        pass

    import torch
    from transformers import AutoTokenizer

    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        from w0_smoke_gate import load_desklib_model
    except ImportError:
        load_desklib_model = _load_desklib_inline

    repo = "desklib/ai-text-detector-v1.01"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 60.0:
            batch_size = 128
        elif vram_gb >= 35.0:
            batch_size = 64
        elif vram_gb < 20.0:
            batch_size = 16
            max_length = min(max_length, 512)
    log(f"[ext_desklib] Loading tokenizer & model {repo} on {device} (bs={batch_size}, max_len={max_length})...")
    tok = AutoTokenizer.from_pretrained(repo)
    model = load_desklib_model(repo, device=device)
    log(f"[ext_desklib] Model loaded; scoring {len(eval_df):,} docs...")

    texts = eval_df["text"].astype(str).tolist()
    n = len(texts)
    lengths = np.array([len(t) for t in texts], dtype=np.int32)
    order = np.argsort(lengths, kind="stable")

    ckpt_dir = out_dir / "predictions" / "_partial_ext_desklib"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    partial_path = ckpt_dir / "desklib_partial.npz"
    load_path = partial_path if partial_path.is_file() else (out_dir / "predictions" / "_partial_desklib" / "desklib_partial.npz")
    start_i = 0
    if load_path.is_file():
        prev = np.load(load_path)
        if int(prev["n"]) == n:
            logits_out = prev["logits_out"].astype(np.float32)
            start_i = int(prev["next_i"])
            log(f"[ext_desklib] Resuming from index {start_i:,}/{n:,}")
        else:
            logits_out = np.zeros(n, dtype=np.float32)
    else:
        logits_out = np.zeros(n, dtype=np.float32)

    t0 = time.time()
    done = start_i
    with torch.no_grad():
        for i in range(start_i, n, batch_size):
            b_idx = order[i : i + batch_size].tolist()
            enc = tok(
                [texts[j] for j in b_idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            amp_dt = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    lg = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["logits"]
                if not torch.isfinite(lg).all():
                    lg = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["logits"]
            else:
                lg = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["logits"]
            logits_out[b_idx] = lg.squeeze(-1).float().cpu().numpy()
            done += len(b_idx)
            if done % 2000 < batch_size:
                log(f"[ext_desklib] processed {done:,}/{n:,} ({time.time() - t0:.1f}s)")
            if done % 10000 < batch_size:
                np.savez(partial_path, n=n, next_i=i + batch_size, logits_out=logits_out)
            if (time.time() - t0) >= max_minutes * 60.0 and (i + batch_size) < n:
                np.savez(partial_path, n=n, next_i=i + batch_size, logits_out=logits_out)
                log(f"[ext_desklib] Clean wall-clock pause at {done:,}/{n:,} ({time.time() - t0:.1f}s) for sync-down.")
                del model
                _clear_cuda()
                return None

    del model
    _clear_cuda()
    import shutil
    shutil.rmtree(ckpt_dir, ignore_errors=True)

    meta = {
        "run_id": "ext_desklib",
        "model_key": "ext_desklib",
        "hf_repo": repo,
        "custom_loader": "DesklibAIDetectionModel",
        "trained_on_raid": True,
        "barred_from_raid_ood_claims": True,
        "n_docs": int(n),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return _save_standard_npz(out_dir / "predictions" / "ext_desklib.npz", eval_df, logits_out, meta)


def run_ext_radar(
    eval_df: pd.DataFrame, out_dir: Path, batch_size: int = 64, max_length: int = 512, max_minutes: float = 24.0
) -> Optional[Path]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    repo = "TrustSafeAI/RADAR-Vicuna-7B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 60.0:
            batch_size = 128
        elif vram_gb >= 35.0:
            batch_size = 96
        elif vram_gb < 20.0:
            batch_size = 32
    log(f"[ext_radar] Loading tokenizer & model {repo} on {device} (bs={batch_size}, max_len={max_length})...")
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForSequenceClassification.from_pretrained(repo).to(device).eval()
    log(f"[ext_radar] Model loaded; scoring {len(eval_df):,} docs...")

    texts = eval_df["text"].astype(str).tolist()
    n = len(texts)
    lengths = np.array([len(t) for t in texts], dtype=np.int32)
    order = np.argsort(lengths, kind="stable")

    ckpt_dir = out_dir / "predictions" / "_partial_ext_radar"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    partial_path = ckpt_dir / "radar_partial.npz"
    load_path = partial_path if partial_path.is_file() else (out_dir / "predictions" / "_partial_radar" / "radar_partial.npz")
    start_i = 0
    if load_path.is_file():
        prev = np.load(load_path)
        if int(prev["n"]) == n:
            logits_out = prev["logits_out"].astype(np.float32)
            start_i = int(prev["next_i"])
            log(f"[ext_radar] Resuming from index {start_i:,}/{n:,}")
        else:
            logits_out = np.zeros(n, dtype=np.float32)
    else:
        logits_out = np.zeros(n, dtype=np.float32)

    t0 = time.time()
    done = start_i
    with torch.no_grad():
        for i in range(start_i, n, batch_size):
            b_idx = order[i : i + batch_size].tolist()
            enc = tok(
                [texts[j] for j in b_idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            amp_dt = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    lg = model(**enc).logits.float()
            else:
                lg = model(**enc).logits.float()
            # Mandatory inverted-label fix: index 0 = AI, index 1 = Human
            # z_ai = logits[:, 0] - logits[:, 1] => sigmoid(z_ai) == softmax(logits, -1)[:, 0] == P(AI)
            z_ai = (lg[:, 0] - lg[:, 1]).cpu().numpy()
            logits_out[b_idx] = z_ai
            done += len(b_idx)
            if done % 2000 < batch_size:
                log(f"[ext_radar] processed {done:,}/{n:,} ({time.time() - t0:.1f}s)")
            if done % 10000 < batch_size:
                np.savez(partial_path, n=n, next_i=i + batch_size, logits_out=logits_out)
            if (time.time() - t0) >= max_minutes * 60.0 and (i + batch_size) < n:
                np.savez(partial_path, n=n, next_i=i + batch_size, logits_out=logits_out)
                log(f"[ext_radar] Clean wall-clock pause at {done:,}/{n:,} ({time.time() - t0:.1f}s) for sync-down.")
                del model
                _clear_cuda()
                return None

    del model
    _clear_cuda()
    import shutil
    shutil.rmtree(ckpt_dir, ignore_errors=True)

    meta = {
        "run_id": "ext_radar",
        "model_key": "ext_radar",
        "hf_repo": repo,
        "max_length": max_length,
        "inverted_label_fix_applied": True,
        "trained_on_raid": False,
        "barred_from_raid_ood_claims": False,
        "n_docs": int(n),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return _save_standard_npz(out_dir / "predictions" / "ext_radar.npz", eval_df, logits_out, meta)


def main() -> int:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W5 Zero-Shot & External Refs.")
    ap.add_argument(
        "--target", choices=["zs_surprisal", "ext_desklib", "ext_radar", "refs", "all"], default="all"
    )
    ap.add_argument("--data-dir", default="/content/parsec_work/data")
    ap.add_argument("--traj-dir", default="/content/parsec_work/trajectories")
    ap.add_argument("--out-dir", default="/content/parsec_work/out")
    ap.add_argument("--max-minutes", type=float, default=24.0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    traj_dir = Path(args.traj_dir)
    out_dir = Path(args.out_dir)
    eval_df = _load_eval_df(data_dir, traj_dir)

    if args.target in ("zs_surprisal", "all"):
        run_zs_surprisal(eval_df, out_dir, max_minutes=args.max_minutes)
    if args.target in ("ext_desklib", "refs", "all"):
        run_ext_desklib(eval_df, out_dir, max_minutes=args.max_minutes)
    if args.target in ("ext_radar", "refs", "all"):
        run_ext_radar(eval_df, out_dir, max_minutes=args.max_minutes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
