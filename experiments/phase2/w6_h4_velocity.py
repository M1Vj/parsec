#!/usr/bin/env python3
"""Stage W6 — H4 Micro-Paraphrase Manifold Contraction Velocity & Early-Kill Pilot.

CLI args: ``--stage {pilot,full} --data-dir --pred-dir --out-dir --backbone-ckpt``
  - ``pilot`` (Burst 1 = Early-Kill Gate, 30 min / 9 CU):
      * Generates ``M=4`` micro-paraphrases via ``Qwen/Qwen3-4B`` vLLM on a
        locked 1,000-doc pilot (500 ESL vs 500 AI/paraphrase from ``eval_vel``).
      * Computes perplexity contraction ``DeltaPPL(x) = (PPL(x) - mean(PPL(T(x)))) / PPL(x)``
        via ``Qwen/Qwen2.5-1.5B``.
      * Computes backbone logit velocity ``v(x) = |f(x) - mean(f(T(x)))|`` and
        trajectory variance ``sigma2_T(x) = Var(f(T(x)))`` using ``--backbone-ckpt``
        (e.g., ``ModernBERT-large`` checkpoint).
      * Evaluates pure-NumPy linear/rank separability AUROC on ``(v, sigma2_T, DeltaPPL)``
        between ESL (0) and AI/paraphrase (1), writing ``w6_pilot_report.json``
        with explicit ``gate_passed: auroc >= 0.60`` and verdict
        ``PILOT_PASS`` vs ``PILOT_KILL``.
  - ``full`` (Bursts 2-5, ONLY if pilot passes):
      * Runs on ``calib_vel`` (2,000 docs) + ``eval_vel`` (6,000 docs),
        resumable via shard checkpointing, and archives compact velocity features
        to ``<out-dir>/predictions/h4_velocity.npz``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


def ensure_env_vllm() -> None:
    if importlib.util.find_spec("vllm") is None:
        print("[w6_h4] Installing vllm in isolated env_vllm...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])
    if importlib.util.find_spec("cutlass") is None:
        try:
            spec = importlib.util.find_spec("vllm.model_executor.warmup.minimax_m3_msa_warmup")
            if spec and spec.origin:
                p = Path(spec.origin)
                txt = p.read_text(encoding="utf-8")
                if "PARSEC_CUTLASS_GUARD" not in txt:
                    p.write_text(
                        "# PARSEC_CUTLASS_GUARD: skip optional MiniMax-M3 CUTLASS warmup when cutlass is absent\n"
                        "def minimax_m3_msa_warmup(*args, **kwargs):\n"
                        "    return None\n",
                        encoding="utf-8",
                    )
                    print("[w6_h4] Applied optional-cutlass warmup guard for non-MiniMax models.", flush=True)
        except Exception as exc:
            print(f"[w6_h4] Optional warmup guard skipped ({exc})", flush=True)

import numpy as np
import pandas as pd

QWEN3_4B_REPO = "Qwen/Qwen3-4B"
PPL_MODEL_REPO = "Qwen/Qwen2.5-1.5B"
NUM_MICRO_PARAPHRASES = 4
EARLY_KILL_AUROC = 0.60
SEED_H4 = 20261204


def log(msg: str) -> None:
    print(f"[w6_h4] {msg}", flush=True)


def clear_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pure_numpy_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney U AUROC in pure NumPy (handles ties)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pure_numpy_logreg_cv_auroc(X: np.ndarray, y: np.ndarray, l2: float = 1.0, seed: int = SEED_H4) -> float:
    """5-fold out-of-fold L2-regularized Newton-IRLS linear separability AUROC."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    oof = np.zeros(n, dtype=np.float64)

    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Xtr = np.hstack([np.ones((len(tr), 1)), (X[tr] - mu) / sd])
        Xte = np.hstack([np.ones((len(te), 1)), (X[te] - mu) / sd])
        ytr = y[tr]

        w = np.zeros(d + 1, dtype=np.float64)
        reg = np.eye(d + 1, dtype=np.float64) * l2
        reg[0, 0] = 1e-6
        for _ in range(25):
            z = np.clip(Xtr @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            W = np.clip(p * (1.0 - p), 1e-8, None)
            grad = Xtr.T @ (p - ytr) + reg @ w
            hess = (Xtr.T * W) @ Xtr + reg
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.linalg.norm(step) < 1e-6:
                break
        oof[te] = Xte @ w

    return pure_numpy_auroc(y.astype(int), oof)


def generate_micro_paraphrases_vllm(
    texts: Sequence[str],
    m: int = NUM_MICRO_PARAPHRASES,
    max_input_tokens: int = 1500,
    gpu_mem_util: float = 0.85,
    partial_path: Optional[Path] = None,
    max_minutes: float = 38.0,
) -> Optional[List[List[str]]]:
    """Generate M fast micro-paraphrases per text via Qwen/Qwen3-4B.

    Installs vLLM ONLY on >=22GB GPUs BEFORE importing transformers (avoiding mid-process
    transformers module mismatches); uses 4-bit NF4 bitsandbytes + resumable partial
    checkpointing on 16GB T4 GPUs.
    """
    import torch

    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 80.0
    )
    use_vllm = torch.cuda.is_available() and vram_gb >= 22.0
    if use_vllm:
        try:
            ensure_env_vllm()
        except Exception as exc:
            log(f"vLLM install failed ({exc}); using transformers path.")
            use_vllm = False
    elif torch.cuda.is_available() and importlib.util.find_spec("bitsandbytes") is None:
        log("Installing bitsandbytes for 16GB T4 4-bit NF4 Qwen3-4B generation...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN3_4B_REPO)
    prompts: List[str] = []
    sys_msg = (
        "Lightly rephrase the passage into clean, fluent English while keeping all facts "
        "and approximate length unchanged. Output ONLY the rewritten text."
    )
    for txt in texts:
        ids = tok.encode(str(txt or ""), add_special_tokens=False)
        if len(ids) > max_input_tokens:
            ids = ids[:max_input_tokens]
            clipped = tok.decode(ids, skip_special_tokens=True)
        else:
            clipped = str(txt or "")
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Lightly paraphrase:\n\n{clipped}"},
        ]
        try:
            p = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    vllm_dtype = "bfloat16" if major >= 8 else "half"

    if use_vllm:
        try:
            from vllm import LLM, SamplingParams

            log(f"Launching vLLM {QWEN3_4B_REPO} ({vllm_dtype}, {vram_gb:.1f}GB) for {len(texts)} docs x M={m}...")
            llm_kwargs: Dict[str, Any] = {
                "model": QWEN3_4B_REPO,
                "dtype": vllm_dtype,
                "max_model_len": 4096 if vram_gb >= 22.0 else 2048,
                "gpu_memory_utilization": gpu_mem_util,
                "trust_remote_code": False,
                # Avoid CPU-starving torch.compile / cudagraph capture that triggers Colab 10s proxy ReadTimeout
                "enforce_eager": True,
            }
            try:
                llm = LLM(**llm_kwargs, kernel_config={"enable_cutedsl_warmup": False})
            except TypeError:
                llm = LLM(**llm_kwargs)
            sp = SamplingParams(
                n=m,
                temperature=0.7,
                top_p=0.9,
                max_tokens=640,
                seed=SEED_H4,
            )
            outputs = llm.generate(prompts, sp)
            results: List[List[str]] = []
            for idx, out in enumerate(outputs):
                cands = [(cand.text.strip() or str(texts[idx])) for cand in out.outputs]
                while len(cands) < m:
                    cands.append(str(texts[idx]))
                results.append(cands[:m])
            del llm
            clear_cuda()
            return results
        except Exception as vllm_exc:
            log(
                f"vLLM unavailable ({type(vllm_exc).__name__}: {vllm_exc}); "
                "falling back cleanly to batched transformers generation for Qwen3-4B..."
            )
            clear_cuda()

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dt = torch.bfloat16 if major >= 8 else torch.float16
    if torch.cuda.is_available() and vram_gb < 22.0:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            QWEN3_4B_REPO, quantization_config=bnb_cfg, device_map="auto"
        ).eval()
        bs = 4
    else:
        model = AutoModelForCausalLM.from_pretrained(QWEN3_4B_REPO, dtype=dt).to(
            "cuda" if torch.cuda.is_available() else "cpu"
        ).eval()
        bs = 16 if vram_gb >= 35.0 else 8

    n = len(prompts)
    order = np.argsort([len(p) for p in prompts], kind="stable")
    results = [[str(texts[i])] * m for i in range(n)]
    done_mask = np.zeros(n, dtype=bool)
    if partial_path is not None and partial_path.is_file():
        prev = pd.read_parquet(partial_path)
        for row in prev.itertuples(index=False):
            idx = int(row.orig_idx)
            if 0 <= idx < n:
                results[idx] = [str(getattr(row, f"para_{j}")) for j in range(m)]
                done_mask[idx] = True
        log(f"Resumed {int(done_mask.sum())}/{n} docs from {partial_path}")

    def _save_partial() -> None:
        if partial_path is None:
            return
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        done_ids = [i for i in range(n) if done_mask[i]]
        rec: Dict[str, Any] = {"orig_idx": done_ids}
        for j in range(m):
            rec[f"para_{j}"] = [results[i][j] for i in done_ids]
        pd.DataFrame(rec).to_parquet(partial_path, index=False)

    def _gen_subbatch(sub_ids: List[int]) -> None:
        try:
            enc = tok(
                [prompts[j] for j in sub_ids],
                padding=True,
                truncation=True,
                max_length=1536,
                return_tensors="pt",
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=384,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_return_sequences=m,
                pad_token_id=tok.pad_token_id,
            )
            dec = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            for pos_in_b, orig_i in enumerate(sub_ids):
                results[orig_i] = [
                    (dec[pos_in_b * m + j].strip() or str(texts[orig_i])) for j in range(m)
                ]
                done_mask[orig_i] = True
            del enc, gen
        except torch.cuda.OutOfMemoryError:
            clear_cuda()
            if len(sub_ids) <= 1:
                raise
            mid = len(sub_ids) // 2
            _gen_subbatch(sub_ids[:mid])
            _gen_subbatch(sub_ids[mid:])

    remaining = [int(i) for i in order.tolist() if not done_mask[i]]
    torch.manual_seed(SEED_H4)
    t0 = time.time()
    max_sec = max(120.0, float(max_minutes) * 60.0)
    with torch.no_grad():
        for i in range(0, len(remaining), bs):
            b_idx = remaining[i : i + bs]
            _gen_subbatch(b_idx)
            done = int(done_mask.sum())
            if done % 32 < bs or done == n:
                log(f"  [HF/Qwen3-4B] generated {done}/{n} x M={m} ({time.time() - t0:.1f}s)")
                _save_partial()
            if (time.time() - t0) >= max_sec and done < n:
                _save_partial()
                log(f"  [budget] Clean pause at {done}/{n} docs ({time.time() - t0:.1f}s); saved partial.")
                del model
                clear_cuda()
                return None
    if partial_path is not None and partial_path.is_file():
        partial_path.unlink(missing_ok=True)
    del model
    clear_cuda()
    return results


def compute_perplexities(
    texts: Sequence[str], batch_size: int = 8, max_length: int = 1024
) -> np.ndarray:
    """Compute document perplexity via Qwen/Qwen2.5-1.5B."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    major = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 0
    amp_dt = torch.bfloat16 if (device == "cuda" and major >= 8) else (torch.float16 if device == "cuda" else torch.float32)
    tok = AutoTokenizer.from_pretrained(PPL_MODEL_REPO)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        PPL_MODEL_REPO,
        dtype=amp_dt,
    ).to(device).eval()

    n = len(texts)
    order = np.argsort([len(str(t or "")) for t in texts], kind="stable")
    ppls = np.ones(n, dtype=np.float32)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            b_idx = order[i : i + batch_size].tolist()
            enc = tok(
                [str(texts[j] or "") for j in b_idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            else:
                lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            shift_ids = ids[:, 1:]
            shift_mask = mask[:, 1:].bool()
            for row_i, doc_pos in enumerate(b_idx):
                valid = shift_mask[row_i]
                if not valid.any():
                    ppls[doc_pos] = 1.0
                else:
                    nll = F.cross_entropy(
                        lg[row_i, :-1][valid].float(), shift_ids[row_i][valid], reduction="mean"
                    )
                    ppls[doc_pos] = float(torch.exp(nll.clamp(max=20.0)).cpu().item())
            del lg

    del model
    clear_cuda()
    return ppls


def score_backbone_logits(
    texts: Sequence[str],
    backbone_ckpt: str,
    batch_size: int = 64,
    max_length: int = 1024,
) -> np.ndarray:
    """Compute scalar binary AI logits using the specified Phase 2 backbone checkpoint."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    major = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 0
    amp_dt = torch.bfloat16 if (device == "cuda" and major >= 8) else (torch.float16 if device == "cuda" else torch.float32)
    tok = AutoTokenizer.from_pretrained(backbone_ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(
        backbone_ckpt,
        dtype=(torch.bfloat16 if amp_dt == torch.bfloat16 else torch.float32),
    ).to(device).eval()

    n = len(texts)
    order = np.argsort([len(str(t or "")) for t in texts], kind="stable")
    logits_out = np.zeros(n, dtype=np.float32)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            b_idx = order[i : i + batch_size].tolist()
            enc = tok(
                [str(texts[j] or "") for j in b_idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    lg = model(**enc).logits.float()
            else:
                lg = model(**enc).logits.float()
            if lg.ndim == 2 and lg.shape[1] >= 2:
                z = (lg[:, 1] - lg[:, 0]).cpu().numpy()
            else:
                z = lg.squeeze(-1).cpu().numpy()
            logits_out[b_idx] = z

    del model
    clear_cuda()
    return logits_out


def compute_velocity_bundle(
    df: pd.DataFrame,
    backbone_ckpt: str,
    cache_para_path: Optional[Path] = None,
    m: int = NUM_MICRO_PARAPHRASES,
    max_minutes: float = 38.0,
) -> Optional[Dict[str, np.ndarray]]:
    """Generate/load M micro-paraphrases and compute (v, sigma2_T, delta_ppl, base_logit)."""
    orig_texts = df["text"].astype(str).tolist()
    n = len(orig_texts)

    if cache_para_path is not None and cache_para_path.is_file():
        log(f"Resuming cached micro-paraphrases from {cache_para_path}")
        pdf = pd.read_parquet(cache_para_path)
        para_lists = [[str(pdf.iloc[i][f"para_{j}"]) for j in range(m)] for i in range(n)]
    else:
        partial_path = (
            cache_para_path.with_name(f".partial_{cache_para_path.name}")
            if cache_para_path is not None
            else None
        )
        para_lists = generate_micro_paraphrases_vllm(
            orig_texts, m=m, partial_path=partial_path, max_minutes=max_minutes
        )
        if para_lists is None:
            return None
        if cache_para_path is not None:
            cache_para_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {"id": df["id"].astype(str).tolist()}
            for j in range(m):
                rec[f"para_{j}"] = [para_lists[i][j] for i in range(n)]
            pd.DataFrame(rec).to_parquet(cache_para_path, index=False)
            log(f"Checkpointed micro-paraphrases -> {cache_para_path}")

    flat_all = list(orig_texts)
    for j in range(m):
        flat_all.extend(para_lists[i][j] for i in range(n))

    all_ppls = compute_perplexities(flat_all)
    ppl_orig = all_ppls[:n]
    ppl_para = np.stack([all_ppls[(j + 1) * n : (j + 2) * n] for j in range(m)], axis=1)
    mean_ppl_para = ppl_para.mean(axis=1)
    delta_ppl = ((ppl_orig - mean_ppl_para) / np.maximum(ppl_orig, 1e-6)).astype(np.float32)

    all_logits = score_backbone_logits(flat_all, backbone_ckpt=backbone_ckpt)
    f_orig = all_logits[:n]
    f_para = np.stack([all_logits[(j + 1) * n : (j + 2) * n] for j in range(m)], axis=1)
    mean_f_para = f_para.mean(axis=1)
    logit_velocity = np.abs(f_orig - mean_f_para).astype(np.float32)
    signed_velocity = (mean_f_para - f_orig).astype(np.float32)
    traj_variance = np.var(f_para, axis=1).astype(np.float32)

    return {
        "base_logit": f_orig.astype(np.float32),
        "mean_para_logit": mean_f_para.astype(np.float32),
        "logit_velocity": logit_velocity,
        "signed_velocity": signed_velocity,
        "traj_variance": traj_variance,
        "ppl_orig": ppl_orig.astype(np.float32),
        "mean_ppl_para": mean_ppl_para.astype(np.float32),
        "delta_ppl": delta_ppl,
    }


def run_pilot(data_dir: Path, out_dir: Path, backbone_ckpt: str, max_minutes: float = 38.0) -> int:
    vel_df = pd.read_parquet(data_dir / "vel_roots.parquet")
    ev = vel_df[vel_df["vel_split"] == "eval_vel"].copy()
    rng = np.random.default_rng(SEED_H4)

    esl_pool = ev[ev["vel_stratum"] == "eval_esl"]
    ai_pool = ev[(ev["y"] == 1) & (ev["vel_stratum"].isin(["eval_paraphrase", "eval_clean_raid"]))]
    n_esl = min(500, len(esl_pool))
    n_ai = min(500, len(ai_pool))
    pilot_df = pd.concat(
        [
            esl_pool.iloc[rng.choice(len(esl_pool), size=n_esl, replace=False)].assign(_pilot_y=0),
            ai_pool.iloc[rng.choice(len(ai_pool), size=n_ai, replace=False)].assign(_pilot_y=1),
        ],
        ignore_index=True,
    )
    log(f"Locked H4 pilot set: {len(pilot_df)} docs (ESL={n_esl}, AI/paraphrase={n_ai})")

    cache_path = out_dir / "velocity_texts" / "pilot_micro_paraphrases.parquet"
    bundle = compute_velocity_bundle(
        pilot_df, backbone_ckpt=backbone_ckpt, cache_para_path=cache_path, max_minutes=max_minutes
    )
    if bundle is None:
        log("Pilot micro-paraphrase generation paused cleanly on --max-minutes; resume next burst.")
        return 0

    y_pilot = pilot_df["_pilot_y"].to_numpy(dtype=int)
    X_pilot = np.column_stack(
        [
            bundle["logit_velocity"],
            bundle["signed_velocity"],
            bundle["traj_variance"],
            bundle["delta_ppl"],
        ]
    )
    au_linear = pure_numpy_logreg_cv_auroc(X_pilot, y_pilot)
    au_dppl = max(
        pure_numpy_auroc(y_pilot, -bundle["delta_ppl"]),
        pure_numpy_auroc(y_pilot, bundle["delta_ppl"]),
    )
    au_vel = max(
        pure_numpy_auroc(y_pilot, -bundle["logit_velocity"]),
        pure_numpy_auroc(y_pilot, bundle["logit_velocity"]),
    )
    au_best = max(au_linear, au_dppl, au_vel)
    gate_passed = bool(au_best >= EARLY_KILL_AUROC)
    verdict = "PILOT_PASS" if gate_passed else "PILOT_KILL"

    report = {
        "stage": "W6_pilot",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backbone_ckpt": backbone_ckpt,
        "micro_paraphraser": QWEN3_4B_REPO,
        "ppl_model": PPL_MODEL_REPO,
        "m": NUM_MICRO_PARAPHRASES,
        "n_esl": int(n_esl),
        "n_ai_paraphrase": int(n_ai),
        "auroc_linear_cv": round(au_linear, 5),
        "auroc_delta_ppl_rank": round(au_dppl, 5),
        "auroc_velocity_rank": round(au_vel, 5),
        "auroc_gate_metric": round(au_best, 5),
        "threshold": EARLY_KILL_AUROC,
        "gate_passed": gate_passed,
        "verdict": verdict,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "w6_pilot_report.json"
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"H4 Pilot Verdict: {verdict} (auroc={au_best:.4f}, threshold={EARLY_KILL_AUROC})")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


def run_full(
    data_dir: Path,
    out_dir: Path,
    backbone_ckpt: str,
    shard_idx: int = 0,
    num_shards: int = 1,
    force_ignore_pilot: bool = False,
    max_minutes: float = 38.0,
) -> int:
    rep_path = out_dir / "w6_pilot_report.json"
    if not force_ignore_pilot:
        if not rep_path.is_file():
            raise RuntimeError(f"Missing pilot gate report {rep_path}; run --stage pilot first.")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if not rep.get("gate_passed", False):
            log("H4 Early-Kill Pilot reported PILOT_KILL; aborting full Bursts 2-5 to save 36 CU.")
            return 0

    vel_df = pd.read_parquet(data_dir / "vel_roots.parquet").reset_index(drop=True)
    indices = np.array_split(np.arange(len(vel_df)), num_shards)[shard_idx]
    sub_df = vel_df.iloc[indices].reset_index(drop=True)
    suf = "" if num_shards <= 1 else f"_s{shard_idx}of{num_shards}"
    cache_path = out_dir / "velocity_texts" / f"full_micro_paraphrases{suf}.parquet"
    bundle = compute_velocity_bundle(
        sub_df, backbone_ckpt=backbone_ckpt, cache_para_path=cache_path, max_minutes=max_minutes
    )
    if bundle is None:
        log(f"Full shard {shard_idx}/{num_shards} paused cleanly on --max-minutes; resume next burst.")
        return 0

    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    npz_path = pred_dir / f"h4_velocity{suf}.npz"
    meta = {
        "stage": "W6_full",
        "backbone_ckpt": backbone_ckpt,
        "micro_paraphraser": QWEN3_4B_REPO,
        "ppl_model": PPL_MODEL_REPO,
        "m": NUM_MICRO_PARAPHRASES,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n_docs": int(len(sub_df)),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    np.savez_compressed(
        npz_path,
        doc_ids=sub_df["id"].to_numpy(dtype=str),
        source_ids=sub_df["source_id"].to_numpy(dtype=str),
        vel_splits=sub_df["vel_split"].to_numpy(dtype=str),
        vel_strata=sub_df["vel_stratum"].to_numpy(dtype=str),
        y_true=sub_df["y"].to_numpy(dtype=np.int32),
        is_esl=sub_df["is_esl"].to_numpy(dtype=bool),
        metadata_json=np.array(json.dumps(meta, sort_keys=True)),
        **bundle,
    )
    sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()[:16]
    log(f"Archived {npz_path} ({npz_path.stat().st_size / (1024**2):.2f} MB, sha256={sha})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W6 H4 Velocity & Early-Kill Pilot.")
    ap.add_argument("--stage", choices=["pilot", "full"], required=True)
    ap.add_argument("--data-dir", default="/content/parsec_work/data")
    ap.add_argument("--pred-dir", default="/content/parsec_work/out/predictions")
    ap.add_argument("--out-dir", default="/content/parsec_work/out")
    ap.add_argument("--backbone-ckpt", required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--force-ignore-pilot", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=38.0)
    args = ap.parse_args()

    if args.stage == "pilot":
        return run_pilot(
            Path(args.data_dir), Path(args.out_dir), args.backbone_ckpt, max_minutes=args.max_minutes
        )
    return run_full(
        Path(args.data_dir),
        Path(args.out_dir),
        args.backbone_ckpt,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        force_ignore_pilot=args.force_ignore_pilot,
        max_minutes=args.max_minutes,
    )


if __name__ == "__main__":
    raise SystemExit(main())
