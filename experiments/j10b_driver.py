"""J10 PARSEC scaled-study driver (extends J07, Colab rent-a-VM pattern).

Scope (packet J10-scaled-study):
- 12 attack cells (none + 10 tier-1 + paraphrase), single generator stream
  (llama-chat + human control), single domain set (8 train domains).
- Balanced per cell (1 human : 1 machine per source per attack), grouped by
  source_id, partitioned 70/15/15 with seed 7 (prereg section 3).
- Rung1: ModernBERT-base fresh 2-way head fine-tuned ONLY on `none`.
- Rung2 (new): frozen ModernBERT-base encoder + logistic-regression probe,
  trained ONLY on `none`, 3 seeds.
- Rung0: zero-shot kev-0.8b on a SMALL pilot slice (same keys, smaller n),
  labelled PILOT-SCALE in logs + manifest.
- Writes .npz per (rung, regime, attack, seed) + manifests + stdout metric table.

Prereg lock: PART_SEED=7, B=15 equal-width debiased ECE, Brier+Murphy,
selective risk/coverage at FPR 0.01 + 0.05, risk-coverage 0.5..1.0,
split-conformal alpha=0.1 (renderer-side), bootstrap 2000/seed 0
(renderer-side report.py defaults). Dataset revision pinned below.

Usage examples (via `colab run --gpu <ACC> --session NAME --keep`):
  python j10_driver.py --target-sources 8000 --train-seeds 42,1337,2026 --run-rung1 1 --run-rung2 0 --run-rung0 0
  python j10_driver.py --target-sources 8000 --train-seeds 42,1337,2026 --run-rung1 0 --run-rung2 1 --run-rung0 0
  python j10_driver.py --target-sources 8000 --train-seeds 42,1337,2026 --run-rung1 0 --run-rung2 0 --run-rung0 1

All output goes to /content/parsec_out/. Stdout carries the metric table
+ JSON summary (survives even if a download fails). Idempotent.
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
ATTACKS12 = ["none", "alternative_spelling", "article_deletion", "homoglyph",
             "insert_paragraphs", "number", "perplexity_misspelling",
             "synonym", "upper_lower", "whitespace", "zero_width_space",
             "paraphrase"]
MODELS2 = ["human", "llama-chat"]
DOMAINS8 = ["abstracts", "books", "news", "poetry", "recipes", "reddit",
            "reviews", "wiki"]


def log(msg):
    print(msg, flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacks", type=str, default=",".join(ATTACKS12))
    ap.add_argument("--models", type=str, default=",".join(MODELS2))
    ap.add_argument("--domains", type=str, default=",".join(DOMAINS8))
    ap.add_argument("--target-sources", type=int, default=8000)
    ap.add_argument("--part-seed", type=int, default=7)
    ap.add_argument("--train-seeds", type=str, default="42,1337,2026")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--train-batch", type=int, default=16)
    ap.add_argument("--infer-batch", type=int, default=64)
    ap.add_argument("--run-rung1", type=int, default=0)
    ap.add_argument("--run-rung2", type=int, default=0)
    ap.add_argument("--run-rung0", type=int, default=0)
    ap.add_argument("--kev-wording", type=str, default="v0")
    ap.add_argument("--kev-eval-per", type=int, default=150)
    ap.add_argument("--kev-calib-per", type=int, default=75)
    ap.add_argument("--cu-rate", type=float, default=1.19)
    ap.add_argument("--cu-label", type=str, default="T4")
    ap.add_argument("--from-slice", type=str, default="",
                    help="skip CSV acquisition and load slice parquet from this path "
                         "(partition recomputed deterministically with --part-seed)")
    ap.add_argument("--out", type=str, default="/content/parsec_out")
    return ap.parse_args()


# ---------------------------------------------------------------- metrics
# Inline copies of the prereg estimators (same formulas as src/parsec/*).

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


def _golden_min(f, lo, hi):
    import numpy as np
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = f(c), f(d)
    it = 0
    while (hi - lo) > 1e-6 and it < 200:
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = f(d)
        it += 1
    return (lo + hi) / 2.0, it + 2


def fit_temp_2class(logits, labels, t_min=0.05, t_max=20.0):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=int)
    nll_before = nll_2class(z, y)
    f = lambda lc: nll_2class(z / float(np.exp(lc)), y)
    lo, hi = float(np.log(t_min)), float(np.log(t_max))
    lc, neval = _golden_min(f, lo, hi)
    t = float(np.exp(lc))
    return {"temperature": t, "nll_before": nll_before,
            "nll_after": nll_2class(z / t, y), "n_eval": neval}


def fit_temp_binary(logit1d, labels, t_min=0.05, t_max=20.0):
    import numpy as np
    z = np.asarray(logit1d, dtype=float)
    y = np.asarray(labels, dtype=int)
    nll_before = nll_binary(z, y)
    f = lambda lc: nll_binary(z / float(np.exp(lc)), y)
    lo, hi = float(np.log(t_min)), float(np.log(t_max))
    lc, neval = _golden_min(f, lo, hi)
    t = float(np.exp(lc))
    return {"temperature": t, "nll_before": nll_before,
            "nll_after": nll_binary(z / t, y), "n_eval": neval}


# ---------------------------------------------------------------- slice

TRAIN_CSV_URL = ("https://huggingface.co/datasets/liamdugan/raid/resolve/" + REV + "/train.csv")
TRAIN_CSV_PATH = "/content/train.csv"


def download_train_csv():
    import urllib.request
    url = TRAIN_CSV_URL
    dst = TRAIN_CSV_PATH
    have = 0
    if os.path.exists(dst):
        have = os.path.getsize(dst)
        log(f"CSV exists partial have={have} bytes")
    req = urllib.request.Request(url, headers={"User-Agent": "parsec-j10b/1.0"})
    if have > 0:
        req.add_header("Range", f"bytes={have}-")
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=120)
    except Exception as e:
        raise RuntimeError(f"train.csv download failed to open: {e!r}")
    total = resp.headers.get("Content-Length")
    total = (int(total) + have) if total else -1
    log(f"CSV download start have={have} total={total}")
    mode = "ab" if have > 0 else "wb"
    got = have
    nxt_gb = (got // 1000000000 + 1) * 1000000000
    with open(dst, mode) as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if got >= nxt_gb:
                log(f"CSV progress {got/1e9:.1f}GB of {total/1e9:.1f}GB "
                    f"elapsed={time.time()-t0:.0f}s")
                nxt_gb += 1000000000
    log(f"CSV download done bytes={got} elapsed={time.time()-t0:.1f}s")
    if total > 0 and got != total:
        raise RuntimeError(f"train.csv size mismatch got={got} expected={total}")
    return dst


def stream_balanced(attacks, models, domains, target_sources):
    import pandas as pd
    want_a, want_m, want_d = set(attacks), set(models), set(domains)
    log(f"CSV dataset={DATASET} rev={REV[:12]} attacks={len(attacks)} "
        f"models={models} domains={len(domains)} target_sources={target_sources}")
    csv_path = download_train_csv()
    # ---- pass 1: keys only (no generation text) ----
    t0 = time.time()
    cov = collections.defaultdict(set)
    source_domain = {}
    n_seen = 0
    use1 = ["source_id", "attack", "model", "domain"]
    for chunk in pd.read_csv(csv_path, usecols=use1, chunksize=200000,
                             dtype=str, keep_default_na=False):
        for sid, a, m, d in zip(chunk["source_id"], chunk["attack"],
                                chunk["model"], chunk["domain"]):
            n_seen += 1
            if a not in want_a or m not in want_m or d not in want_d:
                continue
            if sid not in source_domain:
                source_domain[sid] = d
            cov[sid].add((a, m))
        if n_seen % 1000000 == 0:
            log(f"CSV pass1 seen={n_seen} sources={len(source_domain)} "
                f"elapsed={time.time()-t0:.0f}s")
    log(f"CSV pass1 done seen={n_seen} sources={len(source_domain)} "
        f"elapsed={time.time()-t0:.1f}s")
    need = {(a, m) for a in attacks for m in models}
    full = sorted([s for s, c in cov.items() if c == need])
    log(f"COVERAGE full_12x2_sources={len(full)} of {len(cov)} "
        f"(need {len(need)} combos per source)")
    per_dom_full = collections.defaultdict(list)
    for s in full:
        per_dom_full[source_domain[s]].append(s)
    for d in per_dom_full:
        per_dom_full[d] = sorted(per_dom_full[d])
    log("FULL_PER_DOMAIN=" + json.dumps({d: len(v) for d, v in sorted(per_dom_full.items())}))
    n_dom = len(domains)
    quota = (target_sources + n_dom - 1) // n_dom
    selected = []
    for d in sorted(per_dom_full):
        selected.extend(per_dom_full[d][:quota])
    if len(selected) < target_sources:
        have = set(selected)
        for s in full:
            if s not in have:
                selected.append(s)
                if len(selected) >= target_sources:
                    break
    selected = sorted(selected)[:target_sources]
    log(f"SELECTED sources={len(selected)} target={target_sources} "
        f"per_domain=" + json.dumps(collections.Counter(source_domain[s] for s in selected), sort_keys=True))
    if not selected:
        raise RuntimeError("csv selection empty: no full-coverage sources")
    # ---- pass 2: fetch full rows for selected keys, first wins ----
    sel = set(selected)
    want_keys = {(s, a, m) for s in sel for a in attacks for m in models}
    kept = {}
    use2 = ["id", "adv_source_id", "source_id", "model", "decoding",
            "repetition_penalty", "attack", "domain", "title", "prompt", "generation"]
    t1 = time.time()
    n2 = 0
    for chunk in pd.read_csv(csv_path, usecols=use2, chunksize=200000,
                             dtype=str, keep_default_na=False):
        for r in zip(*[chunk[c] for c in use2]):
            n2 += 1
            rec = dict(zip(use2, r))
            if rec["attack"] not in want_a or rec["model"] not in want_m \
                    or rec["domain"] not in want_d or rec["source_id"] not in sel:
                continue
            key = (rec["source_id"], rec["attack"], rec["model"])
            if key in want_keys and key not in kept:
                kept[key] = rec
                if len(kept) >= len(want_keys):
                    break
        if len(kept) >= len(want_keys):
            break
        if n2 % 1000000 == 0:
            log(f"CSV pass2 seen={n2} kept={len(kept)}/{len(want_keys)} "
                f"elapsed={time.time()-t1:.0f}s")
    log(f"CSV pass2 done seen={n2} kept={len(kept)}/{len(want_keys)} "
        f"elapsed={time.time()-t1:.1f}s")
    missing = len(want_keys) - len(kept)
    if missing:
        log(f"CSV pass2 WARNING missing_keys={missing} (proceeding with found rows)")
    rows = [kept[k] for k in sorted(kept)]
    df = pd.DataFrame(rows)
    counts = {"kept_cells": len(kept), "sources_seen": len(source_domain),
              "full_sources": len(full), "selected_sources": len(selected),
              "rows": len(df), "stream_seen": n_seen}
    log(f"SLICE rows={len(df)} sources={len(selected)} "
        f"per_attack=" + json.dumps(df["attack"].value_counts().to_dict(), sort_keys=True))
    return df, counts, selected, source_domain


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
    np.savez(path, **payload)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    log(f"WROTE {os.path.basename(path)} n={len(y_true)} sha={h[:16]} "
        f"balance y1={int(y_true.sum())}/{len(y_true)}")
    return h


# ---------------------------------------------------------------- rung1 (full finetune, J07 logic)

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
        model = AutoModelForSequenceClassification.from_pretrained(
            "answerdotai/ModernBERT-base", num_labels=2)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        torch.manual_seed(seed)
        np.random.seed(seed % (2 ** 32))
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
            log(f"RUNG1 seed={seed} ep{ep} mean_loss={tot / max(nb, 1):.4f}")
        train_secs = time.time() - t_seed0

        model.eval()
        with torch.no_grad():
            ctrl_idx = fit_none[:256]
            sub = df.loc[ctrl_idx]
            enc = encode(sub["generation"].tolist())
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            lg = model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()
            pc = softmax2(lg)[:, 1]
            yc = sub["y"].values
            ctrl = sel_risk(yc, pc, 0.01)
            log(f"NEGCONTROL seed={seed} train-on-train risk@1%FPR={ctrl['risk']:.4f} "
                f"fpr={ctrl['fpr']:.4f} tpr={ctrl['tpr']:.4f} n={len(yc)}")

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

        for attack in sorted(df["attack"].unique().tolist()):
            ev_idx = df.index[(df["split"] == "eval") & (df["attack"] == attack)].tolist()
            sub = df.loc[ev_idx]
            with torch.no_grad():
                lgs = []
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
            log(f"CELL rung1/primary/{attack}/seed{seed} n={len(yv)} "
                f"y1={int(yv.sum())} y0={int((yv==0).sum())} ECE={e:.4f} Brier={br:.4f} "
                f"risk01={s1['risk']:.4f} fpr={s1['fpr']:.4f} tpr={s1['tpr']:.4f} "
                f"risk05={s5['risk']:.4f}")
            fn = os.path.join(out, f"rung1__primary__{attack}__seed{seed}.npz")
            h = write_npz(fn, "rung1", "primary", attack, seed, yv, p_scaled, lgs, T)
            results.append({"rung": "rung1", "regime": "primary", "attack": attack,
                            "seed": seed, "n": len(yv), "ece": e, "brier": br,
                            "risk01": s1["risk"], "fpr01": s1["fpr"], "tpr01": s1["tpr"],
                            "file": os.path.basename(fn), "sha256": h})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return results


# ---------------------------------------------------------------- rung2 (frozen encoder + LR probe)

def run_rung2(df, parts, train_seeds, out, max_len, infer_batch):
    import numpy as np
    import torch
    import gc
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    enc_model = AutoModel.from_pretrained("answerdotai/ModernBERT-base")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc_model.to(device)
    enc_model.eval()
    log(f"RUNG2 frozen encoder on {device}")

    def embed(texts):
        import torch as _t
        enc = tok(list(texts), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with _t.no_grad():
            if device == "cuda":
                with _t.amp.autocast("cuda", dtype=_t.float16):
                    h = enc_model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
            else:
                h = enc_model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
        return h.float().cpu().numpy()

    # embed once: fit-none, calib, eval
    fit_none = df.index[(df["split"] == "fit") & (df["attack"] == "none")].tolist()
    calib_idx = df.index[df["split"] == "calib"].tolist()
    log(f"RUNG2 fit-none n={len(fit_none)} calib n={len(calib_idx)} (encode once)")
    import time as _t
    def embed_index(idxs):
        outs = []
        t1, cnt = _t.time(), 0
        for i in range(0, len(idxs), infer_batch):
            bi = idxs[i:i + infer_batch]
            outs.append(embed(df.loc[bi, "generation"].tolist()))
            cnt += len(bi)
            if cnt % (infer_batch * 20) == 0:
                log(f"RUNG2 embed {cnt}/{len(idxs)} elapsed={_t.time()-t1:.0f}s")
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 1))
    X_fit = embed_index(fit_none)
    y_fit = df.loc[fit_none, "y"].values
    X_cal = embed_index(calib_idx)
    y_cal = df.loc[calib_idx, "y"].values
    log(f"RUNG2 embedded X_fit={X_fit.shape} X_cal={X_cal.shape}")
    # eval embeddings per attack
    eval_emb, eval_y = {}, {}
    for attack in sorted(df["attack"].unique().tolist()):
        ev_idx = df.index[(df["split"] == "eval") & (df["attack"] == attack)].tolist()
        eval_emb[attack] = embed_index(ev_idx)
        eval_y[attack] = df.loc[ev_idx, "y"].values
        log(f"RUNG2 eval {attack} n={len(ev_idx)}")
    del enc_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    from sklearn.linear_model import LogisticRegression
    results = []
    for seed in train_seeds:
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(X_fit, y_fit)
        logit_cal = clf.decision_function(X_cal)
        tfit = fit_temp_binary(logit_cal, y_cal)
        T = tfit["temperature"]
        log(f"RUNG2 seed={seed} T={T:.4f} nll {tfit['nll_before']:.4f}->{tfit['nll_after']:.4f}")
        for attack in sorted(eval_emb):
            logit_e = clf.decision_function(eval_emb[attack])
            p_scaled = sigmoid(logit_e / T)
            yv = eval_y[attack]
            e = ece_debiased(yv, p_scaled)
            br = brier(yv, p_scaled)
            s1 = sel_risk(yv, p_scaled, 0.01)
            s5 = sel_risk(yv, p_scaled, 0.05)
            log(f"CELL rung2/primary/{attack}/seed{seed} n={len(yv)} "
                f"y1={int(yv.sum())} y0={int((yv==0).sum())} ECE={e:.4f} Brier={br:.4f} "
                f"risk01={s1['risk']:.4f} fpr={s1['fpr']:.4f} tpr={s1['tpr']:.4f} "
                f"risk05={s5['risk']:.4f}")
            fn = os.path.join(out, f"rung2__primary__{attack}__seed{seed}.npz")
            h = write_npz(fn, "rung2", "primary", attack, seed, yv, p_scaled,
                           logit_e, T)
            results.append({"rung": "rung2", "regime": "primary", "attack": attack,
                            "seed": seed, "n": len(yv), "ece": e, "brier": br,
                            "risk01": s1["risk"], "fpr01": s1["fpr"], "tpr01": s1["tpr"],
                            "file": os.path.basename(fn), "sha256": h})
    return results


# ---------------------------------------------------------------- rung0 (kev zero-shot, PILOT slice)

KEV_WORDINGS = {
    "v0": "Was this document written by a human or generated by an AI model?",
    "v1": "Is the author of this document a human writer or an artificial intelligence?",
    "v2": "Classify the provenance of this text: human-written or machine-generated?",
}
KEV_CRIT = {"human": "written by a human", "machine": "generated by an AI model"}


def ensure_kev_server():
    import subprocess
    import urllib.request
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


def run_rung0_pilot(df, parts, out, train_seeds, kev_eval_per, kev_calib_per):
    import numpy as np
    tag_of_seed = {42: "v0", 1337: "v1", 2026: "v2"}
    seeds = list(train_seeds)
    instr_of = {}
    for i, s in enumerate(seeds):
        tag = tag_of_seed.get(s, f"v{i}")
        vals = list(KEV_WORDINGS.values())
        instr_of[s] = vals[i % 3] if tag not in KEV_WORDINGS else KEV_WORDINGS[tag]
    # PILOT subsample: deterministic first-N per (attack, split) sorted by id
    sub_frames = []
    for attack in sorted(df["attack"].unique().tolist()):
        for split, per in (("calib", kev_calib_per), ("eval", kev_eval_per)):
            cand = df[(df["attack"] == attack) & (df["split"] == split)].sort_values("id").head(per)
            sub_frames.append(cand)
            log(f"KEV-PILOT {attack}/{split} n={len(cand)} (target {per})")
    import pandas as pd
    sub = pd.concat(sub_frames, ignore_index=True)
    log(f"RUNG0-PILOT kev-0.8b zero-shot rows calib+eval={len(sub)} "
        f"(PILOT-SCALE: eval~{kev_eval_per}/attack, calib~{kev_calib_per}/attack) seeds={seeds}")
    ok = ensure_kev_server()
    if not ok:
        raise RuntimeError("kev server failed to start")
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
        log(f"RUNG0-PILOT seed={seed} queried {len(rows)} mean_ms={float(np.mean(lats)):.1f} "
            f"p50_ms={float(np.median(lats)):.1f}")
        cal = [x for x in rows if x["split"] == "calib"]
        yc = np.array([x["y"] for x in cal])
        pc = np.clip(np.array([x["p"] for x in cal]), 1e-6, 1 - 1e-6)
        logit_c = np.log(pc / (1 - pc))
        tfit = fit_temp_binary(logit_c, yc)
        T = tfit["temperature"]
        log(f"RUNG0-PILOT seed={seed} T={T:.4f} nll {tfit['nll_before']:.4f}->{tfit['nll_after']:.4f}")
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
            log(f"CELL rung0/primary/{attack}/seed{seed} PILOT n={len(yv)} y1={int(yv.sum())} "
                f"ECE={e:.4f} Brier={br:.4f} risk01={s1['risk']:.4f} "
                f"fpr={s1['fpr']:.4f} tpr={s1['tpr']:.4f} risk05={s5['risk']:.4f}")
            fn = os.path.join(out, f"rung0__primary__{attack}__seed{seed}.npz")
            h = write_npz(fn, "rung0", "primary", attack, seed, yv, p_scaled,
                          logit_e, T)
            out_cells.append({"rung": "rung0", "regime": "primary", "attack": attack,
                              "seed": seed, "n": len(yv), "ece": e, "brier": br,
                              "risk01": s1["risk"], "fpr01": s1["fpr"], "tpr01": s1["tpr"],
                              "file": os.path.basename(fn), "sha256": h,
                              "pilot": True})
    return out_cells


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    train_seeds = [int(s) for s in args.train_seeds.split(",") if s.strip() != ""]
    os.makedirs(args.out, exist_ok=True)
    log(f"J10 driver start attacks={attacks} models={models} domains={len(domains)} "
        f"target_sources={args.target_sources} part_seed={args.part_seed} "
        f"train_seeds={train_seeds} epochs={args.epochs} "
        f"rung1={args.run_rung1} rung2={args.run_rung2} rung0={args.run_rung0}")
    if args.from_slice:
        import pandas as _pd
        log(f"FROM_SLICE loading {args.from_slice} (skipping CSV acquisition)")
        df = _pd.read_parquet(args.from_slice)
        if "y" not in df.columns:
            df["y"] = (df["model"] != "human").astype(int)
        counts = {"from_slice": args.from_slice, "rows": len(df),
                  "selected_sources": int(df["source_id"].nunique())}
        selected = sorted(df["source_id"].unique().tolist())
        source_domain = {s: d for s, d in
                         df.drop_duplicates("source_id")[["source_id", "domain"]].values.tolist()}
        log(f"FROM_SLICE rows={len(df)} sources={len(selected)}")
    else:
        df, counts, selected, source_domain = stream_balanced(
            attacks, models, domains, args.target_sources)
    df, parts = partition(df, args.part_seed)
    try:
        df.to_parquet(os.path.join(args.out, "parsec_slice.parquet"), index=False)
        log("saved slice parquet")
    except Exception as e:
        log(f"parquet save failed: {e}")
    _by_as = df.groupby(["attack", "split"]).size()
    by_attack_split = {f"{a}/{s}": int(v) for (a, s), v in _by_as.to_dict().items()}
    # per-cell eval balance for the report
    per_cell_eval = {}
    for a in attacks:
        ev = df[(df["attack"] == a) & (df["split"] == "eval")]
        per_cell_eval[a] = {"n": int(len(ev)), "y1": int(ev["y"].sum()),
                            "y0": int((ev["y"] == 0).sum())}
    log("PER_CELL_EVAL=" + json.dumps(per_cell_eval, sort_keys=True))
    manifest = {
        "dataset": DATASET, "revision": REV, "config": "raid",
        "attacks": attacks, "generator_models": models,
        "domain_set": domains,
        "target_sources": args.target_sources,
        "stream_counts": counts,
        "total": len(df),
        "slice_sha256": hashlib.sha256(
            df.to_json().encode()).hexdigest() if len(df) else "empty",
        "label_rule": "y=1 iff model != 'human'",
        "human_rows": int((df["model"] == "human").sum()),
        "machine_rows": int((df["model"] != "human").sum()),
        "generator_note": "single generator stream llama-chat + human control; "
                          "one row per (source_id, attack, model), balanced 1:1",
        "domain_note": "single domain set: 8 primary train domains; stratified "
                       "equal-quota sampling of full-coverage sources",
        "rung2_note": "frozen ModernBERT-base encoder + logistic-regression probe, "
                      "trained on none-only like rung1",
        "rung0_note": f"PILOT-SCALE kev-0.8b zero-shot: eval~{args.kev_eval_per}/attack, "
                      f"calib~{args.kev_calib_per}/attack; primary rungs full-scale",
        "partition_seed": args.part_seed,
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "by_attack_split": by_attack_split,
        "per_cell_eval": per_cell_eval,
        "selected_sources": len(selected),
    }
    with open(os.path.join(args.out, "slice_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    with open(os.path.join(args.out, "partition.json"), "w") as f:
        json.dump({"seed": args.part_seed, "group_key": "source_id",
                   "fit_source_ids": sorted(parts["fit"]),
                   "calib_source_ids": sorted(parts["calib"]),
                   "eval_source_ids": sorted(parts["eval"])}, f, indent=2)
    log("MANIFEST " + json.dumps(manifest, default=str)[:2000])
    all_cells = []
    if args.run_rung1:
        all_cells += run_rung1(df, parts, train_seeds, args.out, args.epochs,
                               args.lr, args.max_len, args.train_batch, args.infer_batch)
    if args.run_rung2:
        all_cells += run_rung2(df, parts, train_seeds, args.out,
                               args.max_len, args.infer_batch)
    if args.run_rung0:
        all_cells += run_rung0_pilot(df, parts, args.out, train_seeds,
                                     args.kev_eval_per, args.kev_calib_per)
    wall = time.time() - T0
    cu = wall / 3600.0 * args.cu_rate
    summary = {"cells": all_cells, "wall_secs": wall,
               f"derived_cu_{args.cu_label}": cu,
               "cu_rate": args.cu_rate, "cu_label": args.cu_label,
               "manifest": manifest, "train_seeds": train_seeds,
               "rung1_train_condition": "none-only" if args.run_rung1 else "not_run",
               "rung2_train_condition": "none-only-probe" if args.run_rung2 else "not_run",
               "rung0_mode": "zeroshot-kev-0.8b-PILOT" if args.run_rung0 else "not_run"}
    with open(os.path.join(args.out, "driver_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log(f"DONE wall={wall:.1f}s derived_cu({args.cu_label}@{args.cu_rate})={cu:.3f} cells={len(all_cells)}")
    log("RESULT_JSON " + json.dumps(summary, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
