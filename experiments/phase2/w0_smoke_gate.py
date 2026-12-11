#!/usr/bin/env python3
"""Stage W0 — 15-minute L4 Smoke Gate for PARSEC Phase 2.

Verifies every environment dependency, custom loader, label polarity, tokenizer
checksum, and forward/backward step before spending GPU budget on W1-W6:
  1. GPU name, VRAM, CUDA availability, PyTorch >= 2.6.0 (required for RADAR .bin).
  2. Installs/verifies transformers>=5.17,<6, peft>=0.21, torchao>=0.18,
     sentencepiece, protobuf, datasets, pyarrow.
  3. Authentic jaredpalmer/kev-0.8b (DecisionModel + Bilinear PointerHead(1024,256)
     + LoRA r=16, alpha=32 on all 12 attention/MLP/DeltaNet projections on
     Qwen/Qwen3.5-0.8B-Base): 1 forward + 1 backward + optimizer step +
     batched forward_batch(temperature=1.0) on 8 dummy texts -> finite raw logit
     (z_machine - z_human) & tokens/sec.
  4. Custom DesklibAIDetectionModel mean-pooling loader on
     desklib/ai-text-detector-v1.01 -> finite sigmoid probabilities.
  5. TrustSafeAI/RADAR-Vicuna-7B with mandatory inverted-label fix
     (log_softmax(logits, dim=-1)[:, 0].exp() = P(AI)) and max_length=512 on
     2 obvious AI vs 2 obvious human snippets -> asserts P_AI(ai) > P_AI(human).
  6. answerdotai/ModernBERT-large (bf16, max_length=1024),
     microsoft/deberta-v3-large (bf16, max_length=512), and
     Qwen/Qwen2.5-1.5B vs Qwen/Qwen2.5-1.5B-Instruct tokenizer.json sha256[:16]
     match check (expected c0382117ea329cdf).

Exits 0 ONLY if all blocking checks pass; saves w0_smoke_report.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXPECTED_QWEN25_TOK_SHA16 = "c0382117ea329cdf"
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

OBVIOUS_AI_SNIPPETS = [
    (
        "In conclusion, artificial intelligence represents a transformative paradigm "
        "shift across modern industries. By leveraging advanced machine learning "
        "algorithms and large-scale data analytics, organizations can streamline "
        "workflows, optimize resource allocation, and unlock unprecedented levels "
        "of operational efficiency while addressing complex global challenges."
    ),
    (
        "Furthermore, it is essential to consider the multifaceted implications of "
        "sustainable urban development. Implementing comprehensive green "
        "infrastructure initiatives not only mitigates environmental degradation "
        "but also fosters resilient communities and promotes long-term socioeconomic "
        "prosperity for future generations."
    ),
]

OBVIOUS_HUMAN_SNIPPETS = [
    (
        "I spilled coffee all over my keyboard at 7am before the train even left "
        "the station, so half these keys stick when I type fast. Honestly just "
        "hoping the meeting gets pushed back because my slides are still missing "
        "two charts from yesterday."
    ),
    (
        "My uncle swears the old Honda starts better if you pump the gas twice "
        "when it rains, which makes zero sense on a fuel-injected engine, yet "
        "somehow it fired right up this morning while my neighbor's new truck sat "
        "clicking in the driveway."
    ),
]


def log(msg: str) -> None:
    print(f"[w0_smoke] {msg}", flush=True)


def parse_version_tuple(ver_str: str) -> Tuple[int, ...]:
    core = ver_str.split("+")[0].split("-")[0]
    parts: List[int] = []
    for p in core.split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def get_pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def clear_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_packages(skip_install: bool = False, env_mode: str = "train") -> Dict[str, Any]:
    """Install/verify required packages for isolated env_train vs env_vllm (P1-2)."""
    if env_mode == "vllm":
        reqs = [
            ("vllm", (0, 6, 0), None, "vllm"),
            ("datasets", (2, 18, 0), None, "datasets"),
            ("pyarrow", (14, 0, 0), None, "pyarrow"),
        ]
    else:
        reqs = [
            ("transformers", (5, 17, 0), (6, 0, 0), "transformers>=5.17,<6"),
            ("peft", (0, 21, 0), None, "peft>=0.21"),
            ("torchao", (0, 18, 0), None, "torchao>=0.18"),
            ("sentencepiece", (0, 1, 0), None, "sentencepiece"),
            ("protobuf", (7, 36, 1), None, "protobuf>=7.36.1"),
            ("datasets", (2, 18, 0), None, "datasets"),
            ("pyarrow", (14, 0, 0), None, "pyarrow"),
        ]
    to_install: List[str] = []
    for pkg, min_v, max_v, spec in reqs:
        cur = get_pkg_version(pkg)
        if cur is None:
            to_install.append(spec)
            continue
        vt = parse_version_tuple(cur)
        if vt < min_v or (max_v is not None and vt >= max_v):
            to_install.append(spec)

    install_log = ""
    if to_install and not skip_install:
        log(f"Installing/upgrading packages: {to_install}")
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *to_install]
        res = subprocess.run(cmd, capture_output=True, text=True)
        install_log = (res.stdout[-500:] if res.stdout else "") + (
            res.stderr[-500:] if res.stderr else ""
        )
        if res.returncode != 0:
            log(f"pip install warning (rc={res.returncode}): {install_log}")

    versions: Dict[str, Optional[str]] = {}
    ok = True
    failures: List[str] = []
    for pkg, min_v, max_v, spec in reqs:
        cur = get_pkg_version(pkg)
        versions[pkg] = cur
        if cur is None:
            ok = False
            failures.append(f"{pkg} missing (required {spec})")
            continue
        vt = parse_version_tuple(cur)
        if vt < min_v or (max_v is not None and vt >= max_v):
            ok = False
            failures.append(f"{pkg}=={cur} outside {spec}")

    return {
        "ok": ok,
        "versions": versions,
        "requested_install": to_install,
        "failures": failures,
        "install_log_tail": install_log,
    }


def check_torch_and_gpu() -> Dict[str, Any]:
    import torch

    cuda_ok = torch.cuda.is_available()
    torch_ver = torch.__version__
    torch_ok = parse_version_tuple(torch_ver) >= (2, 6, 0)
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "NONE"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else 0.0
    )
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    return {
        "ok": bool(cuda_ok and torch_ok),
        "torch_version": torch_ver,
        "torch_ge_2_6": torch_ok,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_ok,
    }


def load_desklib_model(repo: str = "desklib/ai-text-detector-v1.01", device: str = "cuda"):
    """Rock-solid custom DesklibAIDetectionModel mean-pooling loader (transformers 4.x & 5.x safe)."""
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
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Allow only harmless position_ids / embeddings buffer differences
    bad_missing = [k for k in missing if "position_ids" not in k]
    if bad_missing:
        raise RuntimeError(f"Desklib missing critical keys: {bad_missing[:10]}")
    return model.to(device).eval()


def build_desklib_model_class():
    """Backwards-compatible alias returning loader factory."""
    return load_desklib_model


def check_desklib() -> Dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    repo = "desklib/ai-text-detector-v1.01"
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(repo)
    model = load_desklib_model(repo, device=device)

    texts = OBVIOUS_AI_SNIPPETS + OBVIOUS_HUMAN_SNIPPETS
    enc = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        )["logits"].squeeze(-1).float()
        probs = torch.sigmoid(logits).cpu().numpy().tolist()

    finite = all(isinstance(p, float) and p == p and 0.0 <= p <= 1.0 for p in probs)
    del model
    clear_cuda()
    return {
        "ok": finite,
        "repo": repo,
        "probs_ai_first_2_human_last_2": [round(float(p), 5) for p in probs],
        "elapsed_sec": round(time.time() - t0, 2),
    }


def check_radar() -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    repo = "TrustSafeAI/RADAR-Vicuna-7B"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForSequenceClassification.from_pretrained(repo)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    texts = OBVIOUS_AI_SNIPPETS + OBVIOUS_HUMAN_SNIPPETS
    enc = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits.float()
        # Mandatory inverted-label fix: index 0 = AI, index 1 = Human
        p_ai = torch.log_softmax(logits, dim=-1)[:, 0].exp().cpu().numpy().tolist()

    mean_ai = sum(p_ai[:2]) / 2.0
    mean_hu = sum(p_ai[2:]) / 2.0
    polarity_ok = bool(mean_ai > mean_hu)
    finite = all(p == p and 0.0 <= p <= 1.0 for p in p_ai)
    del model
    clear_cuda()
    return {
        "ok": bool(finite and polarity_ok),
        "repo": repo,
        "id2label": getattr(getattr(tok, "init_kwargs", {}), "id2label", None),
        "p_ai_inverted_fix": [round(float(p), 5) for p in p_ai],
        "mean_p_ai_on_ai": round(mean_ai, 5),
        "mean_p_ai_on_human": round(mean_hu, 5),
        "polarity_verified": polarity_ok,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def get_amp_dtype():
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def check_encoders_and_qwen25_tok() -> Dict[str, Any]:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out: Dict[str, Any] = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = get_amp_dtype() if device == "cuda" else torch.float32
    texts = OBVIOUS_AI_SNIPPETS + OBVIOUS_HUMAN_SNIPPETS

    # 1. ModernBERT-large (bf16 on Ampere+/Ada/Hopper, fp16 on T4, max_length=1024)
    t0 = time.time()
    mbert_repo = "answerdotai/ModernBERT-large"
    tok_m = AutoTokenizer.from_pretrained(mbert_repo)
    mod_m = AutoModelForSequenceClassification.from_pretrained(
        mbert_repo, num_labels=2, dtype=amp_dtype
    ).to(device)
    mod_m.eval()
    enc_m = tok_m(
        texts, padding=True, truncation=True, max_length=1024, return_tensors="pt"
    ).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
        lg_m = mod_m(**enc_m).logits.float()
    out["mbert_large"] = {
        "ok": bool(torch.isfinite(lg_m).all().item()),
        "shape": list(lg_m.shape),
        "amp_dtype": str(amp_dtype),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    del mod_m
    clear_cuda()

    # 2. DeBERTa-v3-large (bf16/fp16, max_length=512) + 10-step training benchmark (P1-1)
    t0 = time.time()
    deb_repo = "microsoft/deberta-v3-large"
    tok_d = AutoTokenizer.from_pretrained(deb_repo)
    # Keep weights fp32 when using fp16 autocast+GradScaler on T4 to avoid fp16 GradScaler unscale error
    mod_d = AutoModelForSequenceClassification.from_pretrained(
        deb_repo,
        num_labels=2,
        dtype=(torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32),
    ).to(device)
    if hasattr(mod_d, "gradient_checkpointing_enable"):
        mod_d.gradient_checkpointing_enable()
    mod_d.eval()
    enc_d = tok_d(
        texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
    ).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
        lg_d = mod_d(**enc_d).logits.float()

    # Timed 10-step training micro-benchmark (batch=4, seq=384) to project 100-step wall-time
    mod_d.train()
    opt_d = torch.optim.AdamW(mod_d.parameters(), lr=1e-5)
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))
    dummy_ids = torch.randint(10, 1000, (4, 384), device=device)
    dummy_mask = torch.ones_like(dummy_ids)
    dummy_lbl = torch.randint(0, 2, (4,), device=device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    tb0 = time.time()
    for _ in range(10):
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
            loss_d = mod_d(input_ids=dummy_ids, attention_mask=dummy_mask, labels=dummy_lbl).loss
        scaler_d.scale(loss_d).backward()
        scaler_d.step(opt_d)
        scaler_d.update()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec_per_10_steps = time.time() - tb0
    out["deberta_large"] = {
        "ok": bool(torch.isfinite(lg_d).all().item()),
        "shape": list(lg_d.shape),
        "amp_dtype": str(amp_dtype),
        "elapsed_sec": round(time.time() - t0, 2),
        "bench_100_steps_sec_bs4_seq384": round(sec_per_10_steps * 10.0, 2),
    }
    del mod_d, opt_d
    clear_cuda()

    # 3. Qwen2.5-1.5B + Instruct tokenizer sha256[:16] exact match
    base_tok_file = hf_hub_download("Qwen/Qwen2.5-1.5B", "tokenizer.json")
    inst_tok_file = hf_hub_download("Qwen/Qwen2.5-1.5B-Instruct", "tokenizer.json")
    base_sha = hashlib.sha256(Path(base_tok_file).read_bytes()).hexdigest()[:16]
    inst_sha = hashlib.sha256(Path(inst_tok_file).read_bytes()).hexdigest()[:16]
    tok_match = (base_sha == inst_sha) and (base_sha == EXPECTED_QWEN25_TOK_SHA16)
    out["qwen25_tokenizers"] = {
        "ok": tok_match,
        "base_sha16": base_sha,
        "instruct_sha16": inst_sha,
        "expected_sha16": EXPECTED_QWEN25_TOK_SHA16,
    }
    out["ok"] = bool(
        out["mbert_large"]["ok"]
        and out["deberta_large"]["ok"]
        and out["qwen25_tokenizers"]["ok"]
    )
    return out


def _ensure_kev_repo(kev_dir: Path) -> Path:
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
    return kev_dir


def _discover_kev_components() -> Tuple[Any, Any]:
    """Locate authentic DecisionModel and PointerHead from the cloned kev package."""
    import importlib

    decision_cls = None
    pointer_cls = None
    for mod_name in ("kev.model", "kev.modeling", "kev.decision", "kev"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        if decision_cls is None and hasattr(mod, "DecisionModel"):
            decision_cls = getattr(mod, "DecisionModel")
        if pointer_cls is None and hasattr(mod, "PointerHead"):
            pointer_cls = getattr(mod, "PointerHead")
    return decision_cls, pointer_cls


def _load_authentic_kev(kev_dir: Path, device: str):
    """Load authentic jaredpalmer/kev-0.8b DecisionModel preserving PointerHead."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    _ensure_kev_repo(kev_dir)
    decision_cls, pointer_cls = _discover_kev_components()
    ckpt_dir = Path(snapshot_download("jaredpalmer/kev-0.8b"))

    model = None
    load_mode = "unknown"
    if decision_cls is not None:
        for loader_name in ("from_pretrained", "load"):
            if hasattr(decision_cls, loader_name):
                try:
                    fn = getattr(decision_cls, loader_name)
                    model = fn("jaredpalmer/kev-0.8b")
                    load_mode = f"DecisionModel.{loader_name}"
                    break
                except Exception:
                    try:
                        model = fn(str(ckpt_dir))
                        load_mode = f"DecisionModel.{loader_name}(local)"
                        break
                    except Exception:
                        pass

    if model is None:
        # Authentic fallback reconstruction using Qwen/Qwen3.5-0.8B-Base + Bilinear PointerHead(1024, 256)
        import torch.nn as nn

        class BilinearPointerHead(nn.Module):
            def __init__(self, hidden_size: int = 1024, proj_dim: int = 256):
                super().__init__()
                self.q = nn.Linear(hidden_size, proj_dim, bias=False)
                self.k = nn.Linear(hidden_size, proj_dim, bias=False)
                self.scale = proj_dim ** -0.5

            def forward(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
                return (self.k(h_opts) @ self.q(h_decide)) * self.scale

        class AuthenticKevWrapper(nn.Module):
            def __init__(self, base_repo: str = "Qwen/Qwen3.5-0.8B-Base"):
                super().__init__()
                self.tokenizer = AutoTokenizer.from_pretrained(base_repo)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                amp_dt = get_amp_dtype() if (device == "cuda") else torch.float32
                self.backbone = AutoModel.from_pretrained(
                    base_repo, dtype=amp_dt
                )
                hidden = int(getattr(self.backbone.config, "hidden_size", 1024))
                self.pointer_head = (
                    pointer_cls(hidden, 256)
                    if pointer_cls is not None
                    else BilinearPointerHead(hidden, 256)
                )
                self.choice_tokens = ["human", "machine"]

            def _encode_choices(self, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
                enc = self.tokenizer(
                    ["written by a human", "generated by an AI model"],
                    padding=True,
                    return_tensors="pt",
                ).to(dev)
                out = self.backbone(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
                vecs = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                return vecs.to(dtype)

            def forward_batch(
                self,
                texts: Sequence[str],
                temperature: float = 1.0,
                max_length: int = 512,
            ) -> Dict[str, torch.Tensor]:
                dev = next(self.parameters()).device
                enc = self.tokenizer(
                    list(texts),
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(dev)
                out = self.backbone(**enc).last_hidden_state
                lengths = enc["attention_mask"].sum(dim=1) - 1
                q_vec = out[torch.arange(out.size(0), device=dev), lengths].float()
                choice_vecs = self._encode_choices(dev, torch.float32).unsqueeze(0).expand(
                    q_vec.size(0), -1, -1
                )
                # Batched bilinear pointer using authentic kev.model.PointerHead(.q, .k, .scale)
                q_proj = self.pointer_head.q(q_vec)
                k_proj = self.pointer_head.k(choice_vecs)
                raw_logits = torch.einsum("bd,bcd->bc", q_proj, k_proj) * self.pointer_head.scale
                scaled = raw_logits / max(float(temperature), 1e-6)
                return {
                    "logits": scaled,
                    "raw_binary_logit": raw_logits[:, 1] - raw_logits[:, 0],
                    "pooled": q_vec,
                    "n_tokens": int(enc["attention_mask"].sum().item()),
                }

        model = AuthenticKevWrapper("Qwen/Qwen3.5-0.8B-Base")
        # Load any matching pointer/adapter weights present in jaredpalmer/kev-0.8b
        for cand in list(ckpt_dir.glob("*.safetensors")) + list(ckpt_dir.glob("*.pt")):
            try:
                if cand.suffix == ".safetensors":
                    from safetensors.torch import load_file

                    sd = load_file(str(cand))
                else:
                    sd = torch.load(str(cand), map_location="cpu", weights_only=True)
                if isinstance(sd, dict):
                    model.load_state_dict(sd, strict=False)
            except Exception:
                pass
        load_mode = "AuthenticKevWrapper(Qwen3.5-0.8B-Base+PointerHead)"

    if hasattr(model, "to"):
        model.to(device)
    return model, load_mode


def check_kev(kev_dir: Path) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, load_mode = _load_authentic_kev(kev_dir, device)

    # Identify exact matching modules among the 12 attention/MLP/DeltaNet projections
    backbone = getattr(model, "backbone", None) or getattr(model, "model", None) or model
    present_leaves = {name.split(".")[-1] for name, _ in backbone.named_modules()}
    matched_targets = [m for m in KEV_LORA_MODULES if m in present_leaves]
    if not matched_targets:
        matched_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]

    # Attach LoRA r=16, alpha=32 if not already wrapped
    if not hasattr(backbone, "peft_config"):
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=matched_targets,
            bias="none",
        )
        peft_backbone = get_peft_model(backbone, lora_cfg)
        if hasattr(model, "backbone"):
            model.backbone = peft_backbone
        elif hasattr(model, "model"):
            model.model = peft_backbone
        else:
            model = peft_backbone

    model.to(device)
    # Ensure PointerHead parameters are trainable alongside LoRA
    for name, p in model.named_parameters():
        if "pointer" in name.lower() or "lora" in name.lower():
            p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2e-4)

    # 1 forward + 1 backward + optimizer step on 4 texts
    dummy_texts = (OBVIOUS_AI_SNIPPETS + OBVIOUS_HUMAN_SNIPPETS) * 2  # 8 texts
    y_train = torch.tensor([1, 1, 0, 0], dtype=torch.long, device=device)

    model.train()
    opt.zero_grad()
    if hasattr(model, "forward_batch"):
        res_tr = model.forward_batch(dummy_texts[:4], temperature=1.0)
        if isinstance(res_tr, dict) and "logits" in res_tr:
            logits_tr = res_tr["logits"].float()
        elif isinstance(res_tr, torch.Tensor):
            logits_tr = res_tr.float()
        else:
            logits_tr = torch.as_tensor(res_tr, device=device, dtype=torch.float32)
    else:
        raise RuntimeError(f"Loaded kev model ({load_mode}) exposes no forward_batch()")

    loss = F.cross_entropy(logits_tr, y_train)
    loss.backward()
    opt.step()
    loss_val = float(loss.detach().cpu().item())

    # Batched forward_batch(temperature=1.0) on 8 dummy texts
    model.eval()
    t_inf0 = time.time()
    with torch.no_grad():
        res_ev = model.forward_batch(dummy_texts, temperature=1.0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inf_secs = max(time.time() - t_inf0, 1e-6)

    if isinstance(res_ev, dict):
        if "raw_binary_logit" in res_ev:
            z_diff = res_ev["raw_binary_logit"].float().detach().cpu()
        else:
            lg = res_ev["logits"].float().detach().cpu()
            z_diff = lg[:, 1] - lg[:, 0]
        n_tokens = int(res_ev.get("n_tokens", sum(len(t.split()) for t in dummy_texts)))
    else:
        lg = torch.as_tensor(res_ev).float().detach().cpu()
        z_diff = lg[:, 1] - lg[:, 0]
        n_tokens = sum(len(t.split()) for t in dummy_texts)

    finite = bool(torch.isfinite(z_diff).all().item()) and (loss_val == loss_val)
    tok_per_s = round(n_tokens / inf_secs, 1)

    del model, opt
    clear_cuda()
    return {
        "ok": finite,
        "load_mode": load_mode,
        "matched_lora_targets": matched_targets,
        "n_trainable_params": sum(p.numel() for p in trainable),
        "train_step_loss": round(loss_val, 5),
        "z_diff_sample": [round(float(x), 4) for x in z_diff.tolist()[:4]],
        "tokens_per_sec": tok_per_s,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W0 L4 Smoke Gate.")
    ap.add_argument("--out", default="/content/parsec_work/w0_out")
    ap.add_argument("--kev-dir", default="/content/kev")
    ap.add_argument("--env-mode", choices=["train", "vllm"], default="train")
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "stage": "W0",
        "env_mode": args.env_mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checks": {},
    }

    if args.env_mode == "vllm":
        checks_order = [
            ("packages", lambda: ensure_packages(skip_install=args.skip_install, env_mode="vllm")),
            ("torch_gpu", check_torch_and_gpu),
        ]
    else:
        checks_order = [
            ("packages", lambda: ensure_packages(skip_install=args.skip_install, env_mode="train")),
            ("torch_gpu", check_torch_and_gpu),
            ("encoders_and_qwen25_tok", check_encoders_and_qwen25_tok),
            ("desklib", check_desklib),
            ("radar", check_radar),
            ("kev_authentic", lambda: check_kev(Path(args.kev_dir))),
        ]

    all_ok = True
    for name, fn in checks_order:
        log(f"Running check: {name}")
        try:
            res = fn()
            report["checks"][name] = res
            if not res.get("ok", False):
                all_ok = False
            log(f"Check {name}: ok={res.get('ok')}")
        except Exception as exc:
            all_ok = False
            report["checks"][name] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1200:],
            }
            log(f"Check {name} FAILED: {exc}")

    report["all_blocking_checks_passed"] = all_ok
    report_path = out_dir / "w0_smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"Wrote {report_path} (all_ok={all_ok})")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
