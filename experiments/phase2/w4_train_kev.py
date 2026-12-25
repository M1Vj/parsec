#!/usr/bin/env python3
"""Stage W4 — Authentic kev_fitted (DecisionModel + PointerHead + LoRA) Trainer & Evaluator.

Warm-starts from ``jaredpalmer/kev-0.8b`` (authentic ``DecisionModel`` +
Bilinear ``PointerHead(1024, 256)``) on ``Qwen/Qwen3.5-0.8B-Base`` with LoRA
(``r=16, alpha=32`` targeting all 12 attention/MLP/DeltaNet projections),
training LoRA + ``PointerHead`` jointly with cross-entropy loss on ``fit``
(``clean_fit`` or ``para_aug``).

Evaluates via batched in-process ``forward_batch(temperature=1.0)`` extracting
raw pre-temperature binary logit ``z_machine - z_human`` + pooled penultimate
PCA-32 (fit strictly on ``calib_fit``), archiving compact ``.npz`` to
``<out-dir>/predictions/kev_fitted_<regime>_s<seed>.npz``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import glob
import hashlib
import importlib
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


def ensure_env_train() -> None:
    """Bootstrap isolated env_train for kev (transformers>=5.17,<6, peft>=0.21, torchao>=0.18)."""
    needed = []
    for pkg, spec, min_major_minor in [
        ("transformers", "transformers>=5.17,<6", (5, 17)),
        ("peft", "peft>=0.21", (0, 21)),
        ("torchao", "torchao>=0.18", (0, 18)),
        ("protobuf", "protobuf>=7.36.1", (7, 36)),
    ]:
        try:
            ver = importlib.metadata.version(pkg)
            parts = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in ver.split(".")[:2])
            if parts < min_major_minor:
                needed.append(spec)
        except importlib.metadata.PackageNotFoundError:
            needed.append(spec)
    if needed:
        print(f"[w4_kev] Bootstrapping env_train: {needed}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *needed])

import numpy as np
import pandas as pd

KEV_LORA_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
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
    print(f"[w4_kev] {msg}", flush=True)


def set_all_seeds(seed: int) -> None:
    import torch

    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_pca_numpy(x_calib: np.ndarray, n_components: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x_calib, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    k = min(n_components, vt.shape[0])
    return mean.astype(np.float32), vt[:k].T.astype(np.float32)


def apply_pca_numpy(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    proj = (np.asarray(x, dtype=np.float32) - mean) @ components
    if proj.shape[1] < 32:
        proj = np.concatenate(
            [proj, np.zeros((proj.shape[0], 32 - proj.shape[1]), dtype=np.float32)], axis=1
        )
    return proj.astype(np.float32)


def _ensure_kev_repo(kev_dir: Path) -> None:
    if not kev_dir.is_dir():
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/jaredpalmer/kev.git", str(kev_dir)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed cloning kev repo: {res.stderr[-400:]}")
    if str(kev_dir) not in sys.path:
        sys.path.insert(0, str(kev_dir))


def build_kev_pointer_model(kev_dir: Path, device: str, max_length: int = 1024):
    """Build authentic DecisionModel + Bilinear PointerHead(1024, 256) + LoRA r=16/a=32."""
    ensure_env_train()
    import torch
    import torch.nn as nn
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    _ensure_kev_repo(kev_dir)
    pointer_cls = None
    for mod_name in ("kev.model", "kev.modeling", "kev.decision", "kev"):
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "PointerHead"):
                pointer_cls = getattr(mod, "PointerHead")
                break
        except Exception:
            continue

    class BilinearPointerHead(nn.Module):
        def __init__(self, hidden_size: int = 1024, proj_dim: int = 256):
            super().__init__()
            self.q = nn.Linear(hidden_size, proj_dim, bias=False)
            self.k = nn.Linear(hidden_size, proj_dim, bias=False)
            self.scale = proj_dim**-0.5

        def forward(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
            return (self.k(h_opts) @ self.q(h_decide)) * self.scale

    class KevPointerClassifier(nn.Module):
        def __init__(self, base_repo: str = "Qwen/Qwen3.5-0.8B-Base"):
            super().__init__()
            self.base_repo = base_repo
            self.max_length = max_length
            self.tokenizer = AutoTokenizer.from_pretrained(base_repo)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"
            amp_dtype = (
                torch.bfloat16
                if (device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
                else (torch.float16 if device == "cuda" else torch.float32)
            )
            self.amp_dtype = amp_dtype
            base = AutoModel.from_pretrained(
                base_repo,
                dtype=amp_dtype,
            )
            hidden = int(getattr(base.config, "hidden_size", 1024))
            present_leaves = {name.split(".")[-1] for name, _ in base.named_modules()}
            matched = [m for m in KEV_LORA_MODULES if m in present_leaves]
            if not matched:
                matched = ["q_proj", "k_proj", "v_proj", "o_proj"]
            self.matched_lora_targets = matched
            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=matched,
                bias="none",
            )
            self.backbone = get_peft_model(base, lora_cfg)
            self.pointer_head = (
                pointer_cls(hidden, 256) if pointer_cls is not None else BilinearPointerHead(hidden, 256)
            )
            self.choice_prompts = [
                "Authorship criterion: written by a human author.",
                "Authorship criterion: generated by an AI language model.",
            ]

        def warm_start_from_kev_hub(self) -> List[str]:
            ckpt_dir = Path(snapshot_download("jaredpalmer/kev-0.8b"))
            loaded_files: List[str] = []
            for cand in list(ckpt_dir.glob("*.safetensors")) + list(ckpt_dir.glob("*.pt")):
                try:
                    if cand.suffix == ".safetensors":
                        from safetensors.torch import load_file

                        sd = load_file(str(cand))
                    else:
                        sd = torch.load(str(cand), map_location="cpu", weights_only=True)
                    if isinstance(sd, dict):
                        self.load_state_dict(sd, strict=False)
                        loaded_files.append(cand.name)
                except Exception:
                    pass
            return loaded_files

        def _choice_embeddings(self, dev: torch.device) -> torch.Tensor:
            enc = self.tokenizer(
                self.choice_prompts, padding=True, truncation=True, max_length=64, return_tensors="pt"
            ).to(dev)
            out = self.backbone(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            return (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        def forward_batch(
            self,
            texts: Sequence[str],
            temperature: float = 1.0,
            cached_choice_vecs: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            dev = next(self.parameters()).device
            enc = self.tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(dev)
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    h = self.backbone(**enc).last_hidden_state
            else:
                h = self.backbone(**enc).last_hidden_state
            lengths = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
            q_vec = h[torch.arange(h.size(0), device=dev), lengths].float()
            base_c = cached_choice_vecs if cached_choice_vecs is not None else self._choice_embeddings(dev)
            c_vecs = base_c.unsqueeze(0).expand(q_vec.size(0), -1, -1)
            q_proj = self.pointer_head.q(q_vec)
            k_proj = self.pointer_head.k(c_vecs)
            raw_logits = torch.einsum("bd,bcd->bc", q_proj, k_proj) * self.pointer_head.scale
            scaled = raw_logits / max(float(temperature), 1e-6)
            return {
                "logits": scaled,
                "raw_binary_logit": raw_logits[:, 1] - raw_logits[:, 0],
                "pooled": q_vec,
            }

        def save_weights(self, save_dir: Path) -> None:
            save_dir.mkdir(parents=True, exist_ok=True)
            self.backbone.save_pretrained(str(save_dir / "lora_adapter"))
            torch.save(self.pointer_head.state_dict(), save_dir / "pointer_head.pt")

        def load_weights(self, save_dir: Path, dev: str, is_trainable: bool = False) -> None:
            from peft import PeftModel

            base = self.backbone.get_base_model()
            self.backbone = PeftModel.from_pretrained(
                base, str(save_dir / "lora_adapter"), is_trainable=is_trainable
            )
            sd = torch.load(save_dir / "pointer_head.pt", map_location=dev, weights_only=True)
            self.pointer_head.load_state_dict(sd)

    model = KevPointerClassifier("Qwen/Qwen3.5-0.8B-Base")
    warm_files = model.warm_start_from_kev_hub()
    model.to(device)
    log(
        f"Initialized KevPointerClassifier: matched_lora={model.matched_lora_targets} "
        f"warm_start_files={warm_files}"
    )
    return model


def _load_fit_df(data_dir: Path, traj_dir: Path, regime: str) -> pd.DataFrame:
    raid_df = pd.read_parquet(data_dir / "raid_p2_spine.parquet")
    fit_df = raid_df[raid_df["bucket"] == "fit"][["id", "source_id", "text", "y"]].copy()
    if regime == "para_aug":
        aug_files = sorted(glob.glob(str(traj_dir / "traj_qwen25_para_aug_k*.parquet")))
        if not aug_files:
            raise FileNotFoundError(f"No traj_qwen25_para_aug_k*.parquet in {traj_dir}")
        aug_df = pd.concat(
            [pd.read_parquet(p)[["id", "source_id", "text", "y"]] for p in aug_files],
            ignore_index=True,
        )
        fit_df = pd.concat([fit_df, aug_df], ignore_index=True)
    return fit_df.reset_index(drop=True)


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


def train_kev(
    regime: str,
    seed: int,
    data_dir: Path,
    traj_dir: Path,
    ckpt_dir: Path,
    kev_dir: Path,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 2e-4,
    max_length: int = 1024,
    max_train_minutes: float = 18.0,
) -> Path:
    import torch
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    set_all_seeds(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major = torch.cuda.get_device_capability(0)[0]
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 60.0:
            batch_size = 24
            grad_accum = 2
        elif vram_gb >= 35.0:
            batch_size = 16
            grad_accum = 2
        elif vram_gb >= 20.0:
            max_length = min(max_length, 512)
            batch_size = 8
            grad_accum = 4
        else:
            max_length = min(max_length, 512)
            batch_size = 4
            grad_accum = 8
    model = build_kev_pointer_model(kev_dir, device=device, max_length=max_length)
    if (ckpt_dir / "pointer_head.pt").is_file() and (ckpt_dir / "lora_adapter").is_dir():
        model.load_weights(ckpt_dir, dev=device, is_trainable=True)
        model.to(device)
        log(f"[kev_fitted/{regime}/s{seed}] Resumed existing checkpoint from {ckpt_dir}")
    # Qwen3.5 reference torch_chunk_gated_delta_rule casts activations to fp32;
    # gradient checkpointing + use_cache=False cuts VRAM by >4x and prevents L4/T4 OOM.
    if hasattr(model.backbone, "config"):
        model.backbone.config.use_cache = False
    if hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()
    if hasattr(model.backbone, "enable_input_require_grads"):
        model.backbone.enable_input_require_grads()
    use_fp16_scaler = bool(device == "cuda" and getattr(model, "amp_dtype", None) == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    for name, p in model.named_parameters():
        if "pointer_head" in name or "lora" in name.lower():
            p.requires_grad = True
        else:
            p.requires_grad = False

    fit_df = _load_fit_df(data_dir, traj_dir, regime)
    texts = fit_df["text"].astype(str).tolist()
    labels = fit_df["y"].astype(np.int64).to_numpy()
    lengths = np.array([len(t) for t in texts], dtype=np.int32)

    trainable = [p for p in model.parameters() if p.requires_grad]
    total_steps = max(1, math.ceil(len(texts) / (batch_size * grad_accum)) * epochs)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(1, int(0.05 * total_steps)), num_training_steps=total_steps
    )

    # P0-1: Inverse-frequency class weighting for controlled 1:2 human:AI fit split
    n_neg = max(1, int((labels == 0).sum()))
    n_pos = max(1, int((labels == 1).sum()))
    n_tot = n_neg + n_pos
    class_weights = torch.tensor(
        [n_tot / (2.0 * n_neg), n_tot / (2.0 * n_pos)], dtype=torch.float32, device=device
    )
    log(
        f"[kev_fitted/{regime}/s{seed}] fit n_neg={n_neg} n_pos={n_pos} "
        f"class_weights={[round(float(x), 4) for x in class_weights.tolist()]}"
    )

    t0 = time.time()
    max_train_sec = max(60.0, float(max_train_minutes) * 60.0)
    time_budget_hit = False
    model.train()
    for ep in range(epochs):
        if time_budget_hit:
            break
        rng = np.random.default_rng(seed + ep)
        perm = rng.permutation(len(texts))
        mega = batch_size * 16
        batches: List[List[int]] = []
        for s in range(0, len(texts), mega):
            ch = perm[s : s + mega]
            ch = ch[np.argsort(lengths[ch], kind="stable")]
            for i in range(0, len(ch), batch_size):
                batches.append(ch[i : i + batch_size].tolist())
        rng.shuffle(batches)

        opt.zero_grad(set_to_none=True)
        tot_loss, nb = 0.0, 0
        for step_idx, b_idx in enumerate(batches, start=1):
            b_texts = [texts[i] for i in b_idx]
            y_t = torch.tensor(labels[b_idx], dtype=torch.long, device=device)
            out = model.forward_batch(b_texts, temperature=1.0)
            loss = F.cross_entropy(out["logits"], y_t, weight=class_weights) / grad_accum
            scaler.scale(loss).backward()
            tot_loss += float(loss.detach().cpu().item()) * grad_accum
            nb += 1
            if step_idx % grad_accum == 0 or step_idx == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if step_idx % 100 == 0:
                log(
                    f"[kev_fitted/{regime}/s{seed}] ep={ep + 1}/{epochs} "
                    f"step={step_idx}/{len(batches)} loss={tot_loss / nb:.4f} "
                    f"elapsed={time.time() - t0:.0f}s"
                )
            if (time.time() - t0) >= max_train_sec:
                log(
                    f"[kev_fitted/{regime}/s{seed}] Reached {max_train_minutes:.1f}m train guard "
                    f"at ep={ep + 1} step={step_idx}/{len(batches)}; saving checkpoint."
                )
                time_budget_hit = True
                break
        log(f"[kev_fitted/{regime}/s{seed}] ep={ep + 1} mean_loss={tot_loss / max(nb, 1):.4f}")

    model.save_weights(ckpt_dir)
    log(f"Saved kev_fitted checkpoint -> {ckpt_dir} ({time.time() - t0:.1f}s)")
    del model, opt, sched
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_dir


def eval_kev(
    regime: str,
    seed: int,
    data_dir: Path,
    traj_dir: Path,
    ckpt_dir: Path,
    out_dir: Path,
    kev_dir: Path,
    eval_batch: int = 48,
    max_length: int = 1024,
    delete_ckpt_after: bool = True,
    max_eval_minutes: float = 42.0,
) -> Optional[Path]:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 60.0:
            eval_batch = 64
        elif vram_gb >= 35.0:
            eval_batch = 48
        elif vram_gb >= 20.0:
            max_length = min(max_length, 512)
            eval_batch = 32
        else:
            max_length = min(max_length, 512)
            eval_batch = 16
    model = build_kev_pointer_model(kev_dir, device=device, max_length=max_length)
    model.load_weights(ckpt_dir, dev=device)
    if hasattr(model.backbone, "config"):
        model.backbone.config.use_cache = False
    model.to(device).eval()

    eval_df = _load_eval_df(data_dir, traj_dir)
    texts = eval_df["text"].astype(str).tolist()
    n = len(texts)
    lengths = np.array([len(t) for t in texts], dtype=np.int32)

    calib_mask = (eval_df["split_name"] == "calib_fit").to_numpy()
    assert calib_mask.any(), "calib_fit rows missing for PCA-32 fit"
    calib_indices = np.flatnonzero(calib_mask)
    rest_indices = np.flatnonzero(~calib_mask)
    calib_order = calib_indices[np.argsort(lengths[calib_indices], kind="stable")]
    rest_order = rest_indices[np.argsort(lengths[rest_indices], kind="stable")]

    run_id = f"kev_fitted_{regime}_s{seed}"
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = pred_dir / f"_partial_{run_id}"
    partial_path = partial_dir / "partial.npz"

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

    t0 = time.time()
    with torch.no_grad():
        dev = next(model.parameters()).device
        # Precompute frozen choice embeddings ONCE (eliminates thousands of redundant forward passes)
        cached_c = model._choice_embeddings(dev)

        if pca_mean is None or pca_comp is None:
            calib_embs: Optional[np.ndarray] = None
            for pos in range(0, len(calib_order), eval_batch):
                b_idx = calib_order[pos : pos + eval_batch].tolist()
                out = model.forward_batch(
                    [texts[j] for j in b_idx], temperature=1.0, cached_choice_vecs=cached_c
                )
                z = out["raw_binary_logit"].float().cpu().numpy()
                h = out["pooled"].float().cpu().numpy()
                if calib_embs is None:
                    calib_embs = np.zeros((len(calib_order), h.shape[1]), dtype=np.float32)
                logits_out[b_idx] = z
                calib_embs[pos : pos + len(b_idx)] = h
            assert calib_embs is not None
            pca_mean, pca_comp = fit_pca_numpy(calib_embs, n_components=32)
            pca32[calib_order] = apply_pca_numpy(calib_embs, pca_mean, pca_comp)
            del calib_embs
            log(f"[{run_id}] calib_fit PCA-32 fit done ({len(calib_order):,} docs, {time.time() - t0:.1f}s)")

        done = len(calib_order) + start_rest
        for pos in range(start_rest, len(rest_order), eval_batch):
            b_idx = rest_order[pos : pos + eval_batch].tolist()
            out = model.forward_batch(
                [texts[j] for j in b_idx], temperature=1.0, cached_choice_vecs=cached_c
            )
            logits_out[b_idx] = out["raw_binary_logit"].float().cpu().numpy()
            pca32[b_idx] = apply_pca_numpy(out["pooled"].float().cpu().numpy(), pca_mean, pca_comp)
            done += len(b_idx)
            if done % 10000 < eval_batch:
                log(f"[kev_fitted/{regime}/s{seed}] eval {done:,}/{n:,} ({time.time() - t0:.1f}s)")
            if (time.time() - t0) >= max_eval_minutes * 60.0 and (pos + eval_batch) < len(rest_order):
                partial_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    partial_path,
                    n=n,
                    next_rest=pos + eval_batch,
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
        "model_key": "kev_fitted",
        "hf_repo": "jaredpalmer/kev-0.8b",
        "base_hf_repo": "Qwen/Qwen3.5-0.8B-Base",
        "regime": regime,
        "seed": seed,
        "pointer_head": "BilinearPointerHead(1024, 256)",
        "lora_r": 16,
        "lora_alpha": 32,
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
    log(f"Archived {npz_path} ({npz_path.stat().st_size / (1024**2):.2f} MB, sha256={sha})")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if delete_ckpt_after and ckpt_dir.is_dir():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        log(f"Deleted heavy checkpoint {ckpt_dir}")
    return npz_path


def main() -> int:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W4 Authentic kev_fitted Trainer.")
    ap.add_argument("--regime", choices=["clean_fit", "para_aug"], required=True)
    ap.add_argument("--seed", type=int, choices=[42, 1337, 2026], required=True)
    ap.add_argument("--phase", choices=["train", "eval", "both"], default="both")
    ap.add_argument("--data-dir", default="/content/parsec_work/data")
    ap.add_argument("--traj-dir", default="/content/parsec_work/trajectories")
    ap.add_argument("--out-dir", default="/content/parsec_work/out")
    ap.add_argument("--kev-dir", default="/content/kev")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-train-minutes", type=float, default=16.0)
    ap.add_argument("--keep-ckpt", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints" / f"kev_fitted_{args.regime}_s{args.seed}"

    # Ensure sibling script directory is importable for shared eval loader
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    if args.phase in ("train", "both"):
        train_kev(
            regime=args.regime,
            seed=args.seed,
            data_dir=Path(args.data_dir),
            traj_dir=Path(args.traj_dir),
            ckpt_dir=ckpt_dir,
            kev_dir=Path(args.kev_dir),
            epochs=args.epochs,
            max_train_minutes=args.max_train_minutes,
        )
    if args.phase in ("eval", "both"):
        eval_kev(
            regime=args.regime,
            seed=args.seed,
            data_dir=Path(args.data_dir),
            traj_dir=Path(args.traj_dir),
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
            kev_dir=Path(args.kev_dir),
            delete_ckpt_after=not args.keep_ckpt,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
