"""Rung B: fine-tune ModernBERT-base binary detector on P1 fit slice, infer calib+eval.

Usage: SEED=42 python train_modernbert.py  (one seed per process; run serially)
Reads /content/parsec_slice.parquet, recomputes Partition(seed=1337).
Writes /content/mbert_probs_seed{SEED}.json + updates /content/mbert_throughput.json.
Batch 64, fp16 autocast, grad OFF at inference, 3 epochs, lr 2e-5.
"""
import json, os, time
import numpy as np
import torch

SEED = int(os.environ.get("SEED", "42"))
PART_SEED = 1337
MAX_LEN, TRAIN_BATCH, INFER_BATCH, EPOCHS, LR = 512, 16, 64, 3, 2e-5

t0 = time.time()
import pandas as pd
df = pd.read_parquet("/content/parsec_slice.parquet")
df["y"] = (df["model"] != "human").astype(int)
groups = np.array(sorted(df["source_id"].unique().tolist()))
perm = np.random.default_rng(PART_SEED).permutation(len(groups))
n = len(groups)
fit_ids = set(groups[perm[: int(round(0.70 * n))]].tolist())
cal_ids = set(groups[perm[int(round(0.70 * n)): int(round(0.70 * n)) + int(round(0.15 * n))]].tolist())
df["split"] = df["source_id"].map(lambda s: "fit" if s in fit_ids else ("calib" if s in cal_ids else "eval"))
print(f"seed={SEED}", df["split"].value_counts().to_dict(), flush=True)

import gc
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
model = AutoModelForSequenceClassification.from_pretrained("answerdotai/ModernBERT-base", num_labels=2)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("model on", device, f"mem={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

def encode(texts):
    return tok(list(texts), truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")

def batches(idx, bs, shuffle, seed):
    idx = np.array(idx)
    if shuffle:
        rng = np.random.default_rng(seed)
        idx = idx[rng.permutation(len(idx))]
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]

fit_idx = df.index[df["split"] == "fit"].tolist()
opt = torch.optim.AdamW(model.parameters(), lr=LR)
scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
model.train()
for ep in range(EPOCHS):
    tot, nb = 0.0, 0
    for bi in batches(fit_idx, TRAIN_BATCH, True, SEED + ep):
        sub = df.loc[bi]
        enc = encode(sub["generation"].tolist())
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        y = torch.tensor(sub["y"].values, dtype=torch.long, device=device)
        opt.zero_grad()
        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=mask, labels=y)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            out = model(input_ids=ids, attention_mask=mask, labels=y)
            out.loss.backward()
            opt.step()
        tot += out.loss.item()
        nb += 1
    print(f"ep{ep} mean_loss={tot / max(nb, 1):.4f}", flush=True)
train_secs = time.time() - t0

model.eval()
out_rows, infer_n, infer_t = [], 0, 0.0
with torch.no_grad():
    for split in ["calib", "eval"]:
        idx = df.index[df["split"] == split].tolist()
        for bi in batches(idx, INFER_BATCH, False, 0):
            sub = df.loc[bi]
            enc = encode(sub["generation"].tolist())
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            s = time.time()
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=ids, attention_mask=mask).logits.float()
            else:
                logits = model(input_ids=ids, attention_mask=mask).logits.float()
            if device == "cuda":
                torch.cuda.synchronize()
            infer_t += time.time() - s
            infer_n += len(bi)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            for rid, pp in zip(sub["id"].tolist(), p.tolist()):
                r = df.loc[df["id"] == rid].iloc[0]
                out_rows.append({"id": rid, "split": split, "attack": r["attack"], "y": int(r["y"]), "p": float(pp), "seed": SEED})
json.dump(out_rows, open(f"/content/mbert_probs_seed{SEED}.json", "w"))
thr = {"seed": SEED, "train_secs": round(train_secs, 1), "infer_n": infer_n,
       "infer_secs": round(infer_t, 2), "ex_per_s": round(infer_n / max(infer_t, 1e-6), 2),
       "train_batch": TRAIN_BATCH, "infer_batch": INFER_BATCH, "epochs": EPOCHS, "max_len": MAX_LEN,
       "gpu_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0.0,
       "n_fit": len(fit_idx)}
print(json.dumps(thr), flush=True)
try:
    all_thr = json.load(open("/content/mbert_throughput.json"))
except Exception:
    all_thr = []
all_thr = [t for t in all_thr if t.get("seed") != SEED] + [thr]
json.dump(all_thr, open("/content/mbert_throughput.json", "w"), indent=2)
print("WROTE", len(out_rows), flush=True)
