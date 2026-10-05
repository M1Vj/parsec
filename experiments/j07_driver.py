"""J07 PARSEC experiment driver (Colab T4, rent-a-VM pattern).

Scope (packet J07-experiments):
- Stream RAID pinned revision subsets with source_id grouping.
- Rung0: jaredpalmer/kev-0.8b ZERO-SHOT (no training).
- Rung1: answerdotai/ModernBERT-base fresh 2-way head fine-tuned ONLY on
  the `none` condition (every attacked cell is genuine generalisation).
- Write .npz per (rung, regime, attack, seed) + manifest + print
  pre-registered metric table to stdout.

Prereg lock (no changes after seeing results):
- PART_SEED=7 (PREREGISTRATION.md section 3 data splits).
- B=15 equal-width debiased ECE, Brier+Murphy, selective risk/coverage at
  FPR 0.01 (primary) + 0.05, risk-coverage curve 0.5..1.0, split-conformal
  alpha=0.1, bootstrap 2000/seed 0 (renderer-side, report.py defaults).
- Attacks minimum grid: none, synonym, paraphrase (attack_matrix.yaml).
- Dataset revision 865cac74188466cb0c3b7574a10204007b57a459.

Usage on Colab (via `colab run --gpu T4 --session NAME --keep`):
  python j07_driver.py --per-cell 150 --train-seeds 42 --run-rung0 0 --run-rung1 1
  python j07_driver.py --per-cell 800 --train-seeds 42,1337,2026 --run-rung0 0 --run-rung1 1
  python j07_driver.py --per-cell 800 --run-rung1 0 --run-rung0 1 --kev-wording v0

All output goes to /content/parsec_out/. Stdout carries the metric table
+ JSON summary (survives even if a download fails).
Idempotent and re-runnable.
"""

import argparse
import collections
import hashlib
import json
import os
import sys
import time

T0 = time.time()

REV = "865cac74188466cb0c3b7574a10204007b57a459"
DATASET = "liamdugan/raid"


def log(msg):
    print(msg, flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=150)
    ap.add_argument("--attacks", type=str, default="none,synonym,paraphrase")
    ap.add_argument("--part-seed", type=int, default=7)
    ap.add_argument("--train-seeds", type=str, default="42")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--train-batch", type=int, default=16)
    ap.add_argument("--infer-batch", type=int, default=64)
    ap.add_argument("--run-rung1", type=int, default=1)
    ap.add_argument("--run-rung0", type=int, default=0)
    ap.add_argument("--kev-wording", type=str, default="v0")
    ap.add_argument("--out", type=str, default="/content/parsec_out")
    return ap.parse_args()


# ---------------------------------------------------------------- metrics
# Inline copies of the prereg estimators (same formulas as src/parsec/*).
# The authoritative numbers come from the local report.py renderer; these
# stdout values are the in-flight check that must agree with it.

def _as_np():
    import numpy as np
    return np


def ece_debiased(y, p, n_bins=15):
    import numpy as np
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    n = len(y)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        acc = float(y[m].mean())
        conf = float(p[m].mean())
        gap = abs(acc - conf)
        var = acc * (1 - acc) / nb
        tot += (nb / n) * float(np.sqrt(max(gap * gap - var, 0.0)))
    return tot


def brier(y, p):
    import numpy as np
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def threshold_at_fpr(y, s, target):
    import numpy as np
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    neg = s[y == 0]
    for tau in np.unique(s):
        if float(np.mean(neg >= tau)) <= target:
            return float(tau)
    return float(s.max() + 1e-9)


def sel_risk(y, p, target=0.01, coverage=None):
    import numpy as np
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    tau = threshold_at_fpr(y, p, target)
    n = len(y)
    if coverage is None:
        mask = np.ones(n, dtype=bool)
        cov = 1.0
    else:
        conf = np.maximum(p, 1.0 - p)
        k = max(1, int(round(coverage * n)))
        keep = np.argsort(-conf, kind="stable")[:k]
        mask = np.zeros(n, dtype=bool)
        mask[keep] = True
        cov = float(mask.mean())
    yr, pr = y[mask], p[mask]
    pred = (pr >= tau).astype(int)
    risk = float(np.mean(pred != yr))
    fpr = float(np.mean(pred[yr == 0] == 1)) if (yr == 0).any() else float("nan")
    tpr = float(np.mean(pred[yr == 1] == 1)) if (yr == 1).any() else float("nan")
    return {"tau": tau, "coverage": cov, "risk": risk, "fpr": fpr, "tpr": tpr,
            "n_retained": int(mask.sum()), "n_total": int(n)}


def sigmoid(z):
    import numpy as np
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def softmax2(logits):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_2class(logits, labels):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=int)
    logp = np.log(softmax2(z) + 1e-300)
    return float(-logp[np.arange(z.shape[0]), y].mean())


def nll_binary(logit1d, labels):
    import numpy as np
    z = np.asarray(logit1d, dtype=float)
    y = np.asarray(labels, dtype=int)
    p = np.clip(sigmoid(z), 1e-300, 1.0)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_temp_2class(logits, labels, t_min=0.05, t_max=20.0):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=int)
    nll_before = nll_2class(z, y)
    a, b = float(np.log(t_min)), float(np.log(t_max))
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc = nll_2class(z / float(np.exp(c)), y)
    fd = nll_2class(z / float(np.exp(d)), y)
    it = 0
    while (b - a) > 1e-6 and it < 200:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = nll_2class(z / float(np.exp(c)), y)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = nll_2class(z / float(np.exp(d)), y)
        it += 1
    t = float(np.exp((a + b) / 2.0))
    return {"temperature": t, "nll_before": nll_before,
            "nll_after": nll_2class(z / t, y), "n_eval": it + 2}


def fit_temp_binary(logit1d, labels, t_min=0.05, t_max=20.0):
    import numpy as np
    z = np.asarray(logit1d, dtype=float)
    y = np.asarray(labels, dtype=int)
    nll_before = nll_binary(z, y)
    a, b = float(np.log(t_min)), float(np.log(t_max))
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc = nll_binary(z / float(np.exp(c)), y)
    fd = nll_binary(z / float(np.exp(d)), y)
    it = 0
    while (b - a) > 1e-6 and it < 200:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = nll_binary(z / float(np.exp(c)), y)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = nll_binary(z / float(np.exp(d)), y)
        it += 1
    t = float(np.exp((a + b) / 2.0))
    return {"temperature": t, "nll_before": nll_before,
            "nll_after": nll_binary(z / t, y), "n_eval": it + 2}


# ---------------------------------------------------------------- slice

def stream_slice(attacks, per_cell):
    from datasets import load_dataset
    import pandas as pd
    log(f"STREAM dataset={DATASET} rev={REV[:12]} attacks={attacks} per_cell={per_cell}")
    ds = load_dataset(DATASET, "raid", split="train", revision=REV, streaming=True)
    counts = collections.Counter()
    kept = []
    seen = set()
    for row in ds:
        atk = row.get("attack")
        if atk not in attacks:
            continue
        if counts[atk] >= per_cell:
            if all(counts[a] >= per_cell for a in attacks):
                break
            continue
        rid = row.get("id")
        if rid in seen:
            continue
        seen.add(rid)
        kept.append({
            "id": rid,
            "adv_source_id": row.get("adv_source_id"),
            "source_id": row.get("source_id"),
            "model": row.get("model"),
            "decoding": row.get("decoding"),
            "repetition_penalty": row.get("repetition_penalty"),
            "attack": atk,
            "domain": row.get("domain"),
            "title": row.get("title"),
            "prompt": row.get("prompt"),
            "generation": row.get("generation"),
        })
        counts[atk] += 1
    log(f"SLICE counts={dict(counts)} total={len(kept)}")
    short = [a for a in attacks if counts[a] < per_cell]
    if short:
        log(f"TOPUP from extra for {short}")
        ds2 = load_dataset(DATASET, "raid", split="extra", revision=REV, streaming=True)
        for row in ds2:
            atk = row.get("attack")
            if atk not in short:
                continue
            if counts[atk] >= per_cell:
                short = [a for a in attacks if counts[a] < per_cell]
                if not short:
                    break
                continue
            rid = row.get("id")
            if rid in seen:
                continue
            seen.add(rid)
            kept.append({
                "id": rid, "adv_source_id": row.get("adv_source_id"),
                "source_id": row.get("source_id"), "model": row.get("model"),
                "decoding": row.get("decoding"),
                "repetition_penalty": row.get("repetition_penalty"),
                "attack": atk, "domain": row.get("domain"), "title": row.get("title"),
                "prompt": row.get("prompt"), "generation": row.get("generation"),
            })
            counts[atk] += 1
        log(f"AFTER TOPUP counts={dict(counts)}")
    df = pd.DataFrame(kept)
    return df, dict(counts)


def partition(df, part_seed):
    import numpy as np
    groups = np.array(sorted(df["source_id"].unique().tolist()))
    perm = np.random.default_rng(part_seed).permutation(len(groups))
    n = len(groups)
    n_fit = int(round(0.70 * n))
    n_cal = int(round(0.15 * n))
    fit_ids = set(groups[perm[:n_fit]].tolist())
    cal_ids = set(groups[perm[n_fit:n_fit + n_cal]].tolist())
    eval_ids = set(groups[perm[n_fit + n_cal:]].tolist())
    # LEAK CHECK: zero overlap required
    ov_fe = len(fit_ids & eval_ids)
    ov_fc = len(fit_ids & cal_ids)
    ov_ce = len(cal_ids & eval_ids)
    log(f"PARTITION seed={part_seed} groups fit={len(fit_ids)} calib={len(cal_ids)} eval={len(eval_ids)} "
        f"overlap fit/eval={ov_fe} fit/calib={ov_fc} calib/eval={ov_ce}")
    assert ov_fe == 0 and ov_fc == 0 and ov_ce == 0, "source_id leak across partitions"
    df = df.copy()
    df["split"] = df["source_id"].map(
        lambda s: "fit" if s in fit_ids else ("calib" if s in cal_ids else "eval"))
    df["y"] = (df["model"] != "human").astype(int)
    return df, {"fit": fit_ids, "calib": cal_ids, "eval": eval_ids}


def write_npz(path, rung, regime, attack, seed, y_true, y_prob, logits, temperature):
    import numpy as np
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    assert y_true.ndim == 1 and y_prob.ndim == 1 and len(y_true) == len(y_prob)
    assert len(y_true) > 0
    assert np.all(np.isfinite(y_prob)) and y_prob.min() >= -1e-9 and y_prob.max() <= 1 + 1e-9
    assert set(np.unique(y_true).tolist()).issubset({0, 1})
    payload = {"y_true": y_true, "y_prob": np.clip(y_prob, 0.0, 1.0),
               "rung": np.array(rung), "regime": np.array(regime),
               "attack": np.array(attack), "seed": np.array(seed)}
    if logits is not None:
        logits = np.asarray(logits, dtype=float)
        payload["logits"] = logits
        payload["temperature"] = np.array(float(temperature))
    import hashlib as _hl
    np.savez(path, **payload)
    h = _hl.sha256(open(path, "rb").read()).hexdigest()
    log(f"WROTE {os.path.basename(path)} n={len(y_true)} sha={h[:16]} "
        f"balance y1={int(y_true.sum())}/{len(y_true)}")
    return h


# ---------------------------------------------------------------- rung1

def run_rung1(df, parts, train_seeds, out, epochs, lr, max_len, train_batch, infer_batch):
    import numpy as np
    import torch
    import gc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    results = []
    for seed in train_seeds:
        t_seed0 = time.time()
        # fresh model per seed (no weight carryover)
        model = AutoModelForSequenceClassification.from_pretrained(
            "answerdotai/ModernBERT-base", num_labels=2)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        torch.manual_seed(seed)
        np.random.seed(seed % (2 ** 32))
        # TRAIN ONLY ON none (genuine generalisation to attacked cells)
        fit_none = df.index[(df["split"] == "fit") & (df["attack"] == "none")].tolist()
        n_fit_none = len(fit_none)
        y_fit = df.loc[fit_none, "y"]
        log(f"RUNG1 seed={seed} fit-none n={n_fit_none} "
            f"y1={int(y_fit.sum())} y0={int((y_fit == 0).sum())}")
        assert n_fit_none > 0, "empty fit-none slice"

        def encode(texts):
            return tok(list(texts), truncation=True, max_length=max_len,
                       padding="max_length", return_tensors="pt")

        def batches(idx, bs, shuffle, s):
            idx = np.array(idx)
            if shuffle:
                rng = np.random.default_rng(s)
                idx = idx[rng.permutation(len(idx))]
            for i in range(0, len(idx), bs):
                yield idx[i:i + bs]

        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
        model.train()
        for ep in range(epochs):
            tot, nb = 0.0, 0
            for bi in batches(fit_none, train_batch, True, seed + ep):
                sub = df.loc[bi]
                enc = encode(sub["generation"].tolist())
                ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
                yy = torch.tensor(sub["y"].values, dtype=torch.long, device=device)
                opt.zero_grad()
                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out_ = model(input_ids=ids, attention_mask=mask, labels=yy)
                        loss = out_.loss
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    out_ = model(input_ids=ids, attention_mask=mask, labels=yy)
                    out_.loss.backward()
                    opt.step()
                tot += out_.loss.item()
                nb += 1
            log(f"RUNG1 seed={seed} ep{ep} mean_loss={tot / max(nb, 1):.4f}", )
        train_secs = time.time() - t_seed0

        # NEGATIVE CONTROL: train-on-train must be implausibly good
        model.eval()
        with torch.no_grad():
            # sample up to 256 fit-none rows for the control
            ctrl_idx = fit_none[:256]
            sub = df.loc[ctrl_idx]
            enc = encode(sub["generation"].tolist())
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            lg = model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()
            pc = softmax2(lg)[:, 1]
            yc = sub["y"].values
            ctrl = sel_risk(yc, pc, 0.01)
            log(f"NEGCONTROL seed={seed} train-on-train risk@1%FPR={ctrl['risk']:.4f} "
                f"fpr={ctrl['fpr']:.4f} tpr={ctrl['tpr']:.4f} n={len(yc)} "
                f"(expect implausibly good ~0 risk)")

        # Inference on calib (for T fit) + eval (per-attack cells)
        import time as _t
        calib_idx = df.index[df["split"] == "calib"].tolist()
        all_logits, all_y = [], []
        infer_n, infer_t = 0, 0.0
        with torch.no_grad():
            for bi in batches(calib_idx, infer_batch, False, 0):
                sub = df.loc[bi]
                enc = encode(sub["generation"].tolist())
                ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
                s = _t.time()
                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        lg = model(input_ids=ids, attention_mask=mask).logits.float()
                else:
                    lg = model(input_ids=ids, attention_mask=mask).logits.float()
                if device == "cuda":
                    torch.cuda.synchronize()
                infer_t += _t.time() - s
                infer_n += len(bi)
                all_logits.append(lg.cpu().numpy())
                all_y.append(sub["y"].values)
        import numpy as _np
        cal_logits = _np.concatenate(all_logits, axis=0)
        cal_y = _np.concatenate(all_y, axis=0)
        tfit = fit_temp_2class(cal_logits, cal_y)
        T = tfit["temperature"]
        log(f"RUNG1 seed={seed} T={T:.4f} nll {tfit['nll_before']:.4f}->{tfit['nll_after']:.4f} "
            f"train_secs={train_secs:.1f} infer {infer_n} rows in {infer_t:.1f}s")

        # Per-attack eval cells
        for attack in sorted(df["attack"].unique().tolist()):
            ev_idx = df.index[(df["split"] == "eval") & (df["attack"] == attack)].tolist()
            sub = df.loc[ev_idx]
            with torch.no_grad():
                probs, lgs = [], []
                for bi in batches(ev_idx, infer_batch, False, 0):
                    s2 = df.loc[bi]
                    enc = encode(s2["generation"].tolist())
                    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
                    if device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            lg = model(input_ids=ids, attention_mask=mask).logits.float()
                    else:
                        lg = model(input_ids=ids, attention_mask=mask).logits.float()
                    lgs.append(lg.cpu().numpy())
                lgs = _np.concatenate(lgs, axis=0) if lgs else _np.zeros((0, 2))
                p_scaled = softmax2(lgs / T)[:, 1]
            yv = sub["y"].values
            e = ece_debiased(yv, p_scaled)
            br = brier(yv, p_scaled)
            s1 = sel_risk(yv, p_scaled, 0.01)
            s5 = sel_risk(yv, p_scaled, 0.05)
            log(f"CELL rung1/primary/{attack}/seed{seed} n={len(yv)} " \
                f"y1={int(yv.sum())} ECE={e:.4f} Brier={br:.4f} "
                f"risk01={s1['risk']:.4f} fpr={s1['fpr']:.4f} tpr={s1['tpr']:.4f} "
                f"risk05={s5['risk']:.4f}")
            fn = os.path.join(out, f"rung1__primary__{attack}__seed{seed}.npz")
            h = write_npz(fn, "rung1", "primary", attack, seed, yv, p_scaled, lgs, T)
            results.append({"rung": "rung1", "regime": "primary", "attack": attack,
                            "seed": seed, "n": len(yv), "ece": e, "brier": br,
                            "risk01": s1["risk"], "fpr01": s1["fpr"], "tpr01": s1["tpr"],
                            "file": os.path.basename(fn), "sha256": h})
        # free model before next seed
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return results


# ---------------------------------------------------------------- rung0 (kev zero-shot)

KEV_WORDINGS = {
    "v0": "Was this document written by a human or generated by an AI model?",
    "v1": "Is the author of this document a human writer or an artificial intelligence?",
    "v2": "Classify the provenance of this text: human-written or machine-generated?",
}
KEV_CRIT = {"human": "written by a human", "machine": "generated by an AI model"}


def ensure_kev_server():
    import subprocess
    import urllib.request
    # isolated torchao fix (shared image untouched)
    r = subprocess.run(["pip", "install", "--target=/content/pylibs", "--upgrade", "torchao"],
                       capture_output=True, text=True)
    log("torchao upgrade tail: " + (r.stdout[-300:] if r.stdout else "") + (r.stderr[-300:] if r.stderr else ""))
    if not os.path.exists("/content/kev"):
        r = subprocess.run(["git", "clone", "--depth", "1", "https://github.com/jaredpalmer/kev",
                            "/content/kev"], capture_output=True, text=True)
        log("clone kev: " + (r.stdout[-300:] if r.stdout else "") + (r.stderr[-300:] if r.stderr else ""))
    else:
        log("kev dir exists")
    env = dict(os.environ, PYTHONPATH="/content/kev:/content/pylibs")
    lgf = open("/content/kevserve.log", "ab", buffering=0)
    p = subprocess.Popen(["nohup", "python", "-m", "kev.serve", "--run", "jaredpalmer/kev-0.8b",
                          "--port", "8009"], cwd="/content/kev", env=env,
                         stdout=lgf, stderr=subprocess.STDOUT, start_new_session=True)
    log(f"kev server pid={p.pid}")
    for i in range(40):
        time.sleep(15)
        try:
            m = json.load(urllib.request.urlopen("http://127.0.0.1:8009/v1/models", timeout=10))
            log("KEV MODELS: " + json.dumps(m)[:300])
            return True
        except Exception as e:
            log(f"kev poll {i}: {repr(e)[:120]}")
    log("KEV SERVER NOT READY")
    return False


def kev_ask(text, instr):
    import urllib.request
    payload = {"state": {"document": text[:4000]},
               "questions": {"authorship": {"type": "choice", "instructions": instr,
                                            "criteria": KEV_CRIT}}}
    r = urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:8009/v1/systemone", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}), timeout=300)
    return json.load(r)


def run_rung0(df, parts, out, train_seeds):
    import numpy as np
    # Three wording variants mapped onto the same seed numbers as rung1,
    # so the report matrix (rung x regime x attack x seed) stays dense.
    # regime is "primary" for both rungs; rung distinguishes the model.
    tag_of_seed = {
        42: "v0",
        1337: "v1",
        2026: "v2",
    }
    seeds = list(train_seeds)
    instr_of = {}
    for i, s in enumerate(seeds):
        tag = tag_of_seed.get(s, f"v{i}")
        # order of KEV_WORDINGS values: v0, v1, v2
        vals = list(KEV_WORDINGS.values())
        instr_of[s] = vals[i % 3] if tag not in KEV_WORDINGS else KEV_WORDINGS[tag]
    ok = ensure_kev_server()
    if not ok:
        raise RuntimeError("kev server failed to start")
    sub = df[df["split"] != "fit"].reset_index(drop=True)
    log(f"RUNG0 kev-0.8b zero-shot rows calib+eval={len(sub)} (no training) seeds={seeds}")
    out_cells = []
    for seed in seeds:
        instr = instr_of[seed]
        rows = []
        lats = []
        for _, r in sub.iterrows():
            t1 = time.time()
            ans = kev_ask(r["generation"], instr)["answers"]["authorship"]
            lats.append((time.time() - t1) * 1000.0)
            rows.append({"id": r["id"], "split": r["split"], "attack": r["attack"],
                         "y": int(r["y"]), "p": float(ans["probabilities"]["machine"])})
        log(f"RUNG0 seed={seed} queried {len(rows)} mean_ms={float(np.mean(lats)):.1f} "
            f"p50_ms={float(np.median(lats)):.1f}")
        cal = [x for x in rows if x["split"] == "calib"]
        yc = np.array([x["y"] for x in cal])
        pc = np.clip(np.array([x["p"] for x in cal]), 1e-6, 1 - 1e-6)
        logit_c = np.log(pc / (1 - pc))
        tfit = fit_temp_binary(logit_c, yc)
        T = tfit["temperature"]
        log(f"RUNG0 seed={seed} T={T:.4f} nll {tfit['nll_before']:.4f}->{tfit['nll_after']:.4f}")
        for attack in sorted(df["attack"].unique().tolist()):
            ev = [x for x in rows if x["split"] == "eval" and x["attack"] == attack]
            yv = np.array([x["y"] for x in ev])
            pv_raw = np.clip(np.array([x["p"] for x in ev]), 1e-6, 1 - 1e-6)
            logit_e = np.log(pv_raw / (1 - pv_raw))
            p_scaled = sigmoid(logit_e / T)
            e = ece_debiased(yv, p_scaled)
            br = brier(yv, p_scaled)
            s1 = sel_risk(yv, p_scaled, 0.01)
            s5 = sel_risk(yv, p_scaled, 0.05)
            log(f"CELL rung0/primary/{attack}/seed{seed} n={len(yv)} y1={int(yv.sum())} "
                f"ECE={e:.4f} Brier={br:.4f} risk01={s1['risk']:.4f} "
                f"fpr={s1['fpr']:.4f} tpr={s1['tpr']:.4f} risk05={s5['risk']:.4f}")
            fn = os.path.join(out, f"rung0__primary__{attack}__seed{seed}.npz")
            h = write_npz(fn, "rung0", "primary", attack, seed, yv, p_scaled,
                          logit_e, T)
            out_cells.append({"rung": "rung0", "regime": "primary", "attack": attack,
                              "seed": seed, "n": len(yv), "ece": e, "brier": br,
                              "risk01": s1["risk"], "fpr01": s1["fpr"], "tpr01": s1["tpr"],
                              "file": os.path.basename(fn), "sha256": h})
    return out_cells


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    train_seeds = [int(s) for s in args.train_seeds.split(",") if s.strip() != ""]
    os.makedirs(args.out, exist_ok=True)
    log(f"J07 driver start per_cell={args.per_cell} attacks={attacks} part_seed={args.part_seed} "
        f"train_seeds={train_seeds} epochs={args.epochs} rung1={args.run_rung1} rung0={args.run_rung0}")
    df, counts = stream_slice(attacks, args.per_cell)
    df, parts = partition(df, args.part_seed)
    # persist slice + partition for traceability
    try:
        df.to_parquet(os.path.join(args.out, "parsec_slice.parquet"), index=False)
        log("saved slice parquet")
    except Exception as e:
        log(f"parquet save failed: {e}")
    _by_as = df.groupby(["attack", "split"]).size()
    by_attack_split = {f"{a}/{s}": int(v) for (a, s), v in _by_as.to_dict().items()}
    manifest = {
        "dataset": DATASET, "revision": REV, "config": "raid",
        "attacks": attacks, "per_cell_target": args.per_cell,
        "counts": counts, "total": len(df),
        "slice_sha256": hashlib.sha256(
            df.to_json().encode()).hexdigest() if len(df) else "empty",
        "label_rule": "y=1 iff model != 'human'",
        "human_rows": int((df["model"] == "human").sum()),
        "machine_rows": int((df["model"] != "human").sum()),
        "partition_seed": args.part_seed,
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "by_attack_split": by_attack_split,
        "class_balance_per_cell": {
            f"{a}": {k: int(v) for k, v in
                      df[df["attack"] == a]["y"].value_counts().to_dict().items()}
            for a in attacks},
    }
    with open(os.path.join(args.out, "slice_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    with open(os.path.join(args.out, "partition.json"), "w") as f:
        json.dump({"seed": args.part_seed, "group_key": "source_id",
                   "fit_source_ids": sorted(parts["fit"]),
                   "calib_source_ids": sorted(parts["calib"]),
                   "eval_source_ids": sorted(parts["eval"])}, f, indent=2)
    log("MANIFEST " + json.dumps(manifest, default=str)[:1500])
    all_cells = []
    if args.run_rung1:
        all_cells += run_rung1(df, parts, train_seeds, args.out, args.epochs,
                               args.lr, args.max_len, args.train_batch, args.infer_batch)
    if args.run_rung0:
        all_cells += run_rung0(df, parts, args.out, train_seeds)
    wall = time.time() - T0
    cu = wall / 3600.0 * 1.19
    summary = {"cells": all_cells, "wall_secs": wall, "derived_cu_T4": cu,
               "manifest": manifest, "train_seeds": train_seeds,
               "rung1_train_condition": "none-only" if args.run_rung1 else "not_run",
               "rung0_mode": "zeroshot-kev-0.8b" if args.run_rung0 else "not_run"}
    with open(os.path.join(args.out, "driver_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log(f"DONE wall={wall:.1f}s derived_cu={cu:.3f} cells={len(all_cells)}")
    log("RESULT_JSON " + json.dumps(summary, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
