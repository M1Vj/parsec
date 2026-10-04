"""Spike 2: real throughput (examples/sec, CU/hr) for inference + a short fine-tune
(<10 min) on both backbones, at stated batch size / sequence length.

Prereqs: kev.serve running on port 8009 (see p0_load_decision_head.py STEPS
LAUNCH/POLL_TICKET); ModernBERT-base in the HF cache.

RUN ORDER (one short `colab exec` per step):
  1. KEV_INFER: 20 sequential choice tickets, batch=1, ~72 input tokens.
  2. MBERT_INFER: 64 canned texts, batch=8, pad_len=128.
  3. MBERT_FT: 20 optimisation steps, synthetic 64-text set, batch=8, seq=128.

CU/hr is derived from the measured T4 rate of 1.19 units/hour:
  CU(consumed) = wall_hours * 1.19.

Status 2026-10-04: KEV cold/warm single-ticket times measured (see RESULTS.md);
the 20-ticket loop and MBERT steps were NOT completed — the parsec session was
lost (kernel 404s, CLI state pruned) before they ran. Rerun this file once the
session is re-established; the script is ready.
"""
import os, time

STEP = os.environ.get("SPIKE_STEP", "KEV_INFER")

if STEP == "KEV_INFER":
    import json, urllib.request
    ticket = {"state": "Shoes arrived two weeks late and in the wrong size. "
                       "Also I see two charges on my card.",
              "model": "kev-latest",
              "questions": {"department": {
                  "type": "choice",
                  "instructions": "Which team should handle this?",
                  "criteria": {"shipping": "delivery, timing, items",
                               "billing": "charges, refunds",
                               "support": "how-to, general help"}}}}
    N, dts, server_ms = 20, [], []
    for _ in range(N):
        t1 = time.time()
        req = urllib.request.Request("http://127.0.0.1:8009/v1/systemone",
                                     data=json.dumps(ticket).encode(),
                                     headers={"content-type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
        dts.append(time.time() - t1)
        server_ms.append(resp.get("latency_ms"))
    print("n=%d batch=1 ex_per_sec=%.2f server_ms_mean=%.1f" % (
        N, N / sum(dts), sum(server_ms) / len(server_ms)))

elif STEP == "MBERT_INFER":
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    model = AutoModelForSequenceClassification.from_pretrained(
        "answerdotai/ModernBERT-base", num_labels=2).to("cuda").eval()
    texts = ["This product arrived broken and late."] * 64
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, 64, 8):
            enc = tok(texts[i:i + 8], padding=True, truncation=True,
                      max_length=128, return_tensors="pt").to("cuda")
            model(**enc)
    torch.cuda.synchronize()
    dt = time.time() - t0
    print("n=64 batch=8 seq=128 total_s=%.2f ex_per_sec=%.1f" % (dt, 64 / dt))

elif STEP == "MBERT_FT":
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    model = AutoModelForSequenceClassification.from_pretrained(
        "answerdotai/ModernBERT-base", num_labels=2).to("cuda").train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    texts = ["good product"] * 32 + ["broken late product"] * 32
    enc = tok(texts, padding=True, truncation=True, max_length=128,
              return_tensors="pt").to("cuda")
    lab = torch.tensor([0] * 32 + [1] * 32).to("cuda")
    t0 = time.time()
    for _ in range(20):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(**enc).logits, lab)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    toks = 20 * 8 * 128
    print("steps=20 batch=8 seq=128 total_s=%.1f steps_per_sec=%.2f "
          "tokens_per_sec=%.0f" % (dt, 20 / dt, toks / dt))
