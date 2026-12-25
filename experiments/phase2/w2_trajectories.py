#!/usr/bin/env python3
"""Stage W2 — H100 vLLM Recursive Paraphrase Trajectories (k = 1..4) + BGE Cosine.

Supports sharded, resumable execution by ``(paraphraser, split, dose_k, shard)``:
  - ``qwen25`` -> ``Qwen/Qwen2.5-7B-Instruct`` (calib_traj & para_aug)
  - ``olmo2``  -> ``allenai/OLMo-2-1124-7B-Instruct`` (OOD eval_traj)
  - ``mistral`` -> ``mistralai/Mistral-7B-Instruct-v0.3`` with automatic clean
    fallback to ``ibm-granite/granite-3.1-8b-instruct`` if unavailable.

Enforces ``<= 1500`` input token truncation guard (critical for OLMo-2 4096 ctx),
computes ``BAAI/bge-base-en-v1.5`` semantic cosine similarities ``cos(x_0, x_k)``
and ``cos(x_{k-1}, x_k)``, checkpoints after every dose ``k`` to
``traj_<paraphraser>_<split>_k<k>[_s<i>of<n>].parquet``, and skips completed shards.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


def ensure_env_vllm() -> None:
    """Bootstrap isolated env_vllm on fresh Colab VMs (P1-2: never mixed with kev)."""
    if importlib.util.find_spec("vllm") is None:
        print("[w2_traj] Installing vllm in isolated env_vllm...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])
    # Upstream vLLM 0.34.0 bug: kernel_warmup unconditionally imports minimax_m3_msa_warmup
    # which imports optional `cutlass` even for Qwen/OLMo/Mistral models. Guard it if absent.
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
                    print("[w2_traj] Applied optional-cutlass warmup guard for non-MiniMax models.", flush=True)
        except Exception as exc:
            print(f"[w2_traj] Optional warmup guard skipped ({exc})", flush=True)

import numpy as np
import pandas as pd

PARAPHRASER_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen25": {
        "primary": "Qwen/Qwen2.5-7B-Instruct",
        "fallback": None,
        "max_model_len": 4096,
        "max_input_tokens": 1500,
    },
    "olmo2": {
        "primary": "allenai/OLMo-2-1124-7B-Instruct",
        "fallback": None,
        "max_model_len": 4096,
        "max_input_tokens": 1500,
    },
    "mistral": {
        "primary": "mistralai/Mistral-7B-Instruct-v0.3",
        "fallback": "ibm-granite/granite-3.1-8b-instruct",
        "max_model_len": 4096,
        "max_input_tokens": 1500,
    },
}

SPLIT_TO_ROOT_FILE = {
    "calib_traj": "calib_traj_roots.parquet",
    "eval_traj": "eval_traj_roots.parquet",
    "para_aug": "para_aug_roots.parquet",
}

SYSTEM_PROMPT = (
    "You are an expert editor. Rewrite the provided passage in your own words while "
    "preserving all factual content, intent, and approximate length. Output ONLY the "
    "rewritten passage with no preamble, notes, or commentary."
)

BGE_REPO = "BAAI/bge-base-en-v1.5"


def log(msg: str) -> None:
    print(f"[w2_traj] {msg}", flush=True)


def _shard_suffix(shard_idx: int, num_shards: int) -> str:
    if num_shards <= 1:
        return ""
    return f"_s{shard_idx}of{num_shards}"


def _shard_path(
    out_dir: Path, paraphraser: str, split: str, k: int, shard_idx: int, num_shards: int
) -> Path:
    suf = _shard_suffix(shard_idx, num_shards)
    return out_dir / f"traj_{paraphraser}_{split}_k{k}{suf}.parquet"


def _truncate_to_tokens(tokenizer: Any, texts: Sequence[str], max_input_tokens: int) -> List[str]:
    """Strictly guard input length <= max_input_tokens (prevents OLMo-2 4096 overflow)."""
    out: List[str] = []
    for t in texts:
        ids = tokenizer.encode(str(t or ""), add_special_tokens=False)
        if len(ids) > max_input_tokens:
            ids = ids[:max_input_tokens]
            out.append(tokenizer.decode(ids, skip_special_tokens=True))
        else:
            out.append(str(t or ""))
    return out


def _format_prompts(tokenizer: Any, texts: Sequence[str], max_input_tokens: int) -> List[str]:
    clipped = _truncate_to_tokens(tokenizer, texts, max_input_tokens)
    prompts: List[str] = []
    has_chat = hasattr(tokenizer, "apply_chat_template") and bool(
        getattr(tokenizer, "chat_template", None)
    )
    for t in clipped:
        user_msg = f"Paraphrase the following text faithfully without adding commentary:\n\n{t}"
        if has_chat:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            try:
                prompts.append(
                    tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                )
                continue
            except Exception:
                # Some templates (e.g., Mistral v0.3) disallow a separate system role
                msgs_merged = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user_msg}"}]
                try:
                    prompts.append(
                        tokenizer.apply_chat_template(
                            msgs_merged, tokenize=False, add_generation_prompt=True
                        )
                    )
                    continue
                except Exception:
                    pass
        prompts.append(f"{SYSTEM_PROMPT}\n\n{user_msg}\n\nParaphrased text:\n")
    return prompts


def _load_transformers_paraphraser(
    paraphraser: str,
    use_4bit: bool,
) -> Tuple[Any, Any, str, str]:
    """Load a transformers CausalLM paraphraser (4-bit NF4 on <22GB T4, bf16 SDPA on >=22GB)."""
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = PARAPHRASER_SPECS[paraphraser]
    candidates = [spec["primary"]] + ([spec["fallback"]] if spec["fallback"] else [])
    last_err: Optional[Exception] = None

    load_kwargs: Dict[str, Any] = {"device_map": "auto"}
    if use_4bit:
        if importlib.util.find_spec("bitsandbytes") is None:
            log("Installing bitsandbytes for 16GB T4 4-bit NF4 trajectory generation...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
        load_kwargs["torch_dtype"] = torch.bfloat16 if major >= 8 else torch.float16

    for repo in candidates:
        try:
            loaded_rev = "unknown"
            try:
                loaded_rev = str(getattr(HfApi().model_info(repo), "sha", "unknown"))
            except Exception:
                pass
            tok = AutoTokenizer.from_pretrained(repo)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            model = AutoModelForCausalLM.from_pretrained(repo, **load_kwargs).eval()
            mode_label = "4-bit NF4" if use_4bit else str(load_kwargs.get("torch_dtype"))
            log(f"Loaded {repo} via transformers ({mode_label}, rev={loaded_rev[:12]}).")
            return model, tok, repo, loaded_rev
        except Exception as exc:
            log(f"Transformers candidate {repo} failed ({type(exc).__name__}: {exc}); trying fallback...")
            last_err = exc
    raise RuntimeError(f"All transformers candidates failed for {paraphraser}: {last_err}")


def _generate_transformers_batched(
    model: Any,
    tok: Any,
    paraphraser: str,
    prompts: Sequence[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    batch_size: int = 16,
    partial_path: Optional[Path] = None,
    deadline_monotonic: Optional[float] = None,
) -> Tuple[List[str], bool]:
    """Length-sorted batched generation with optional partial checkpointing & clean time-budget exit."""
    import torch

    torch.manual_seed(seed)
    n = len(prompts)
    outputs: List[str] = [""] * n
    completed_mask = np.zeros(n, dtype=bool)
    if partial_path is not None and partial_path.is_file():
        try:
            prev_p = pd.read_parquet(partial_path)
            if len(prev_p) == n and "gen_text" in prev_p.columns and "done" in prev_p.columns:
                outputs = prev_p["gen_text"].astype(str).tolist()
                completed_mask = prev_p["done"].to_numpy(dtype=bool)
                log(f"  Resumed {int(completed_mask.sum())}/{n} rows from {partial_path.name}")
        except Exception as exc:
            log(f"  Could not resume partial {partial_path.name}: {exc}")

    remaining_indices = [idx for idx in range(n) if not completed_mask[idx]]
    order = sorted(remaining_indices, key=lambda idx: len(prompts[idx]))
    done = int(completed_mask.sum())
    t0 = time.time()
    timed_out = False

    def _save_partial() -> None:
        if partial_path is not None:
            pd.DataFrame({"gen_text": outputs, "done": completed_mask}).to_parquet(
                partial_path, index=False
            )

    def _gen_subbatch(sub_idx: List[int]) -> List[str]:
        sub_prompts = [prompts[j] for j in sub_idx]
        try:
            enc = tok(
                sub_prompts,
                padding=True,
                truncation=True,
                max_length=1536 if len(sub_idx) > 1 else 2048,
                return_tensors="pt",
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=min(max_new_tokens, 640),
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tok.pad_token_id,
            )
            dec = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            del enc, gen
            return [t.strip() for t in dec]
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(sub_idx) <= 1:
                # Truncate extra-long single outlier doc safely on 16GB T4
                enc = tok(
                    sub_prompts,
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    return_tensors="pt",
                ).to(model.device)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(
                    **enc,
                    max_new_tokens=min(max_new_tokens, 512),
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    pad_token_id=tok.pad_token_id,
                )
                dec = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
                del enc, gen
                return [t.strip() for t in dec]
            mid = len(sub_idx) // 2
            log(f"  [HF/{paraphraser}] OOM at bs={len(sub_idx)}; splitting into {mid}+{len(sub_idx)-mid}...")
            return _gen_subbatch(sub_idx[:mid]) + _gen_subbatch(sub_idx[mid:])

    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                log(f"  [budget] Hit --max-minutes at {done}/{n}; saving partial checkpoint and exiting cleanly.")
                _save_partial()
                timed_out = True
                break
            b_idx = order[i : i + batch_size]
            decoded = _gen_subbatch(b_idx)
            for idx_pos, txt in zip(b_idx, decoded):
                outputs[idx_pos] = txt
                completed_mask[idx_pos] = True
            done += len(b_idx)
            if done % max(32, batch_size * 4) < batch_size or done == n:
                _save_partial()
                log(f"  [HF/{paraphraser}] generated {done}/{n} ({time.time() - t0:.1f}s)")

    if not timed_out and partial_path is not None and partial_path.is_file():
        try:
            partial_path.unlink()
        except OSError:
            pass
    return outputs, (not timed_out)


def _init_vllm_engine(paraphraser: str, gpu_mem_util: float) -> Tuple[Any, Any, str, str]:
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    from vllm import LLM

    spec = PARAPHRASER_SPECS[paraphraser]
    candidates = [spec["primary"]]
    if spec["fallback"]:
        candidates.append(spec["fallback"])

    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 80.0
    )
    vllm_dtype = "bfloat16" if major >= 8 else "half"
    max_mlen = int(spec["max_model_len"]) if vram_gb >= 32.0 else min(int(spec["max_model_len"]), 2560)

    last_err: Optional[Exception] = None
    for repo in candidates:
        try:
            log(
                f"Initializing vLLM engine for {repo} "
                f"(dtype={vllm_dtype}, vram={vram_gb:.1f}GB, max_model_len={max_mlen})..."
            )
            rev = "unknown"
            try:
                info = HfApi().model_info(repo)
                rev = str(getattr(info, "sha", "unknown"))
            except Exception:
                pass
            tok = AutoTokenizer.from_pretrained(repo)
            llm_kwargs: Dict[str, Any] = {
                "model": repo,
                "dtype": vllm_dtype,
                "max_model_len": max_mlen,
                "gpu_memory_utilization": float(gpu_mem_util),
                "trust_remote_code": False,
            }
            try:
                llm = LLM(**llm_kwargs, kernel_config={"enable_cutedsl_warmup": False})
            except TypeError:
                llm = LLM(**llm_kwargs)
            log(f"Loaded {repo} (rev={rev[:12]}) successfully.")
            return llm, tok, repo, rev
        except Exception as exc:
            log(f"Candidate {repo} failed ({type(exc).__name__}: {exc}); trying fallback if any...")
            last_err = exc
    raise RuntimeError(f"All paraphraser candidates failed for {paraphraser}: {last_err}")


def compute_bge_cosines(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    batch_size: int = 128,
) -> np.ndarray:
    """Compute paired cosine similarity using BAAI/bge-base-en-v1.5."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    major = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 0
    bge_dtype = (
        torch.bfloat16 if (device == "cuda" and major >= 8)
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    tok = AutoTokenizer.from_pretrained(BGE_REPO)
    model = AutoModel.from_pretrained(BGE_REPO, torch_dtype=bge_dtype).to(device)
    model.eval()

    def encode(texts: Sequence[str]) -> np.ndarray:
        embs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [str(x or "") for x in texts[i : i + batch_size]]
                enc = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                out = model(**enc).last_hidden_state[:, 0]
                out = torch.nn.functional.normalize(out.float(), p=2, dim=-1)
                embs.append(out.cpu().numpy())
        return np.concatenate(embs, axis=0) if embs else np.zeros((0, 768), dtype=np.float32)

    ea = encode(texts_a)
    eb = encode(texts_b)
    cos = np.sum(ea * eb, axis=1).astype(np.float32)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cos


def main() -> int:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W2 vLLM Trajectories.")
    ap.add_argument("--paraphraser", choices=["qwen25", "olmo2", "mistral"], required=True)
    ap.add_argument("--split", choices=["calib_traj", "para_aug", "eval_traj"], required=True)
    ap.add_argument("--k-start", type=int, default=1)
    ap.add_argument("--k-end", type=int, default=4)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--data-dir", default="/content/parsec_work/data")
    ap.add_argument("--out-dir", default="/content/parsec_work/trajectories")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=1600)
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--compute-bge-cosine", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=26.0, help="Clean wall-time budget before exit.")
    args = ap.parse_args()

    t_start_global = time.monotonic()
    deadline_monotonic = t_start_global + float(args.max_minutes) * 60.0 if args.max_minutes > 0 else None

    assert 1 <= args.k_start <= args.k_end <= 4, "Dose k must be within 1..4"
    assert 0 <= args.shard_idx < args.num_shards, "Invalid shard index"

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root_file = data_dir / SPLIT_TO_ROOT_FILE[args.split]
    roots_df = pd.read_parquet(root_file).reset_index(drop=True)
    # Deterministic contiguous sharding
    shard_indices = np.array_split(np.arange(len(roots_df)), args.num_shards)[args.shard_idx]
    shard_df = roots_df.iloc[shard_indices].reset_index(drop=True)
    log(
        f"Loaded {len(shard_df)}/{len(roots_df)} roots for split={args.split} "
        f"shard={args.shard_idx}/{args.num_shards} paraphraser={args.paraphraser} k={args.k_start}..{args.k_end}"
    )

    # Check which doses still need generation
    pending_ks = [
        k
        for k in range(args.k_start, args.k_end + 1)
        if not _shard_path(out_dir, args.paraphraser, args.split, k, args.shard_idx, args.num_shards).is_file()
    ]

    # Recover prior text x_{k-1} if resuming from k_start > 1
    prev_texts: List[str]
    if args.k_start == 1:
        prev_texts = shard_df["text"].astype(str).tolist()
    else:
        prev_path = _shard_path(
            out_dir, args.paraphraser, args.split, args.k_start - 1, args.shard_idx, args.num_shards
        )
        assert prev_path.is_file(), f"Missing prerequisite dose k={args.k_start - 1}: {prev_path}"
        prev_df = pd.read_parquet(prev_path)
        prev_texts = prev_df["text"].astype(str).tolist()

    root_texts = shard_df["text"].astype(str).tolist()
    loaded_repo = PARAPHRASER_SPECS[args.paraphraser]["primary"]
    loaded_rev = "cached"

    if pending_ks:
        import torch

        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 80.0
        )
        max_in_tok = int(PARAPHRASER_SPECS[args.paraphraser]["max_input_tokens"])
        use_vllm = False
        llm = None
        tok = None
        if vram_gb >= 22.0:
            try:
                ensure_env_vllm()
                llm, tok, loaded_repo, loaded_rev = _init_vllm_engine(args.paraphraser, args.gpu_mem_util)
                use_vllm = True
            except Exception as vllm_exc:
                log(
                    f"vLLM unavailable/failed on {vram_gb:.1f}GB GPU ({type(vllm_exc).__name__}: {vllm_exc}); "
                    "falling back cleanly to batched bf16 transformers..."
                )
                use_vllm = False

        if use_vllm:
            from vllm import SamplingParams

            for k in range(args.k_start, args.k_end + 1):
                out_path = _shard_path(
                    out_dir, args.paraphraser, args.split, k, args.shard_idx, args.num_shards
                )
                if out_path.is_file():
                    log(f"Skipping completed dose k={k}: {out_path.name}")
                    prev_texts = pd.read_parquet(out_path)["text"].astype(str).tolist()
                    continue
                if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                    log(f"[budget] Reached --max-minutes before k={k}; exiting cleanly to sync completed doses.")
                    break

                t0 = time.time()
                prompts = _format_prompts(tok, prev_texts, max_input_tokens=max_in_tok)
                partial_path = out_dir / f".partial_{out_path.name}"
                n_tot = len(prompts)
                new_texts = [""] * n_tot
                done_mask = np.zeros(n_tot, dtype=bool)
                if partial_path.is_file():
                    try:
                        prev_p = pd.read_parquet(partial_path)
                        if len(prev_p) == n_tot and "gen_text" in prev_p.columns and "done" in prev_p.columns:
                            new_texts = prev_p["gen_text"].astype(str).tolist()
                            done_mask = prev_p["done"].to_numpy(dtype=bool)
                            log(f"  [vLLM] Resumed {int(done_mask.sum())}/{n_tot} rows from {partial_path.name}")
                    except Exception as exc:
                        log(f"  [vLLM] Could not resume {partial_path.name}: {exc}")
                rem_idx = [idx for idx in range(n_tot) if not done_mask[idx]]
                timed_out_vllm = False
                if rem_idx:
                    sp = SamplingParams(
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_tokens=args.max_new_tokens,
                        seed=args.seed + 1000 * k + args.shard_idx,
                    )
                    chunk_sz = 200 if vram_gb < 35.0 else n_tot
                    for c0 in range(0, len(rem_idx), chunk_sz):
                        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                            pd.DataFrame({"gen_text": new_texts, "done": done_mask}).to_parquet(
                                partial_path, index=False
                            )
                            log(
                                f"  [vLLM/budget] Hit --max-minutes at {int(done_mask.sum())}/{n_tot} for k={k}; "
                                "saved partial checkpoint and exiting cleanly."
                            )
                            timed_out_vllm = True
                            break
                        c_idx = rem_idx[c0 : c0 + chunk_sz]
                        outputs = llm.generate([prompts[idx] for idx in c_idx], sp)
                        for idx, o in zip(c_idx, outputs):
                            new_texts[idx] = (o.outputs[0].text.strip() if o.outputs else "") or prev_texts[idx]
                            done_mask[idx] = True
                        if chunk_sz < n_tot and int(done_mask.sum()) < n_tot:
                            pd.DataFrame({"gen_text": new_texts, "done": done_mask}).to_parquet(
                                partial_path, index=False
                            )
                            log(f"  [vLLM/{args.paraphraser}] checkpointed {int(done_mask.sum())}/{n_tot} for k={k}")
                if timed_out_vllm:
                    break
                new_texts = [t or prev_texts[idx] for idx, t in enumerate(new_texts)]
                if partial_path.is_file():
                    try:
                        partial_path.unlink()
                    except OSError:
                        pass

                step_df = shard_df[
                    [c for c in ("id", "source_id", "bucket", "model", "is_ood_generator", "domain", "y") if c in shard_df.columns]
                ].copy()
                step_df["root_id"] = shard_df["id"].astype(str)
                step_df["id"] = [f"{rid}__{args.paraphraser}_k{k}" for rid in shard_df["id"].astype(str)]
                step_df["attack"] = f"traj_{args.paraphraser}_k{k}"
                step_df["paraphraser"] = args.paraphraser
                step_df["paraphraser_repo"] = loaded_repo
                step_df["paraphraser_rev"] = loaded_rev
                step_df["dose_k"] = int(k)
                step_df["text"] = new_texts
                step_df["prev_text"] = prev_texts
                step_df["cos_to_root"] = np.nan
                step_df["cos_to_prev"] = np.nan
                step_df.to_parquet(out_path, index=False)
                log(f"Saved k={k} -> {out_path.name} ({len(step_df)} rows in {time.time() - t0:.1f}s)")
                prev_texts = new_texts

            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            import os
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            use_4bit = vram_gb < 22.0
            if use_4bit:
                hf_bs = 4 if args.paraphraser == "olmo2" else 8
            else:
                hf_bs = 48 if vram_gb >= 38.0 else 24
            model, tok, loaded_repo, loaded_rev = _load_transformers_paraphraser(
                args.paraphraser, use_4bit=use_4bit
            )
            for k in range(args.k_start, args.k_end + 1):
                out_path = _shard_path(
                    out_dir, args.paraphraser, args.split, k, args.shard_idx, args.num_shards
                )
                if out_path.is_file():
                    log(f"Skipping completed dose k={k}: {out_path.name}")
                    prev_texts = pd.read_parquet(out_path)["text"].astype(str).tolist()
                    continue
                if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                    log(f"[budget] Reached --max-minutes before k={k}; exiting cleanly to sync completed doses.")
                    break
                t0 = time.time()
                prompts = _format_prompts(tok, prev_texts, max_input_tokens=min(max_in_tok, 1024))
                partial_path = out_dir / f".partial_{out_path.name}"
                gen_texts, finished_k = _generate_transformers_batched(
                    model,
                    tok,
                    args.paraphraser,
                    prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + 1000 * k + args.shard_idx,
                    batch_size=hf_bs,
                    partial_path=partial_path,
                    deadline_monotonic=deadline_monotonic,
                )
                if not finished_k:
                    log(f"Partial progress saved for k={k} ({partial_path.name}); stopping burst cleanly.")
                    break
                new_texts = [g or prev_texts[idx] for idx, g in enumerate(gen_texts)]
                step_df = shard_df[
                    [c for c in ("id", "source_id", "bucket", "model", "is_ood_generator", "domain", "y") if c in shard_df.columns]
                ].copy()
                step_df["root_id"] = shard_df["id"].astype(str)
                step_df["id"] = [f"{rid}__{args.paraphraser}_k{k}" for rid in shard_df["id"].astype(str)]
                step_df["attack"] = f"traj_{args.paraphraser}_k{k}"
                step_df["paraphraser"] = args.paraphraser
                step_df["paraphraser_repo"] = loaded_repo
                step_df["paraphraser_rev"] = loaded_rev
                step_df["dose_k"] = int(k)
                step_df["text"] = new_texts
                step_df["prev_text"] = prev_texts
                step_df["cos_to_root"] = np.nan
                step_df["cos_to_prev"] = np.nan
                step_df.to_parquet(out_path, index=False)
                log(f"Saved k={k} -> {out_path.name} ({len(step_df)} rows in {time.time() - t0:.1f}s)")
                prev_texts = new_texts

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.compute_bge_cosine:
        log("Computing BAAI/bge-base-en-v1.5 semantic cosine similarities...")
        for k in range(args.k_start, args.k_end + 1):
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic + 120.0:
                log("[budget] Deferring remaining BGE cosines to resume burst.")
                break
            p = _shard_path(
                out_dir, args.paraphraser, args.split, k, args.shard_idx, args.num_shards
            )
            if not p.is_file():
                continue
            df_k = pd.read_parquet(p)
            if df_k["cos_to_root"].notna().all() and df_k["cos_to_prev"].notna().all():
                log(f"Cosines already present for {p.name}; skipping.")
                continue
            cur_t = df_k["text"].astype(str).tolist()
            prv_t = df_k["prev_text"].astype(str).tolist()
            df_k["cos_to_root"] = compute_bge_cosines(root_texts, cur_t)
            df_k["cos_to_prev"] = compute_bge_cosines(prv_t, cur_t)
            df_k.to_parquet(p, index=False)
            log(
                f"Updated BGE cosines on {p.name}: "
                f"mean_cos_root={float(df_k['cos_to_root'].mean()):.4f} "
                f"mean_cos_prev={float(df_k['cos_to_prev'].mean()):.4f}"
            )

    meta = {
        "stage": "W2",
        "paraphraser": args.paraphraser,
        "resolved_repo": loaded_repo,
        "resolved_rev": loaded_rev,
        "split": args.split,
        "k_range": [args.k_start, args.k_end],
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = (
        out_dir
        / f"meta_{args.paraphraser}_{args.split}_k{args.k_start}to{args.k_end}{_shard_suffix(args.shard_idx, args.num_shards)}.json"
    )
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"Done. Wrote {meta_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
