"""Spike 1: does the open Apache-2.0 decision-model stack load on this T4 and return
calibrated typed probabilities? Smallest usable member + ModernBERT fallback rung.

RUN ORDER (each step is one `colab exec -s parsec -f` call from the local machine;
keep every exec short — long blocking execs drop the CLI connection):
  1. exec this file with step LAUNCH: shallow-clones jaredpalmer/kev (if absent),
     installs torchao>=0.16 into /content/pylibs (session ships 0.10.0, which
     peft 0.21.0 rejects), launches `kev.serve --run jaredpalmer/kev-0.8b`.
     Returns immediately (detached), prints pid.
  2. poll: exec POLL_TICKET (short timeout) until /v1/models is UP, then it sends
     one choice+noul ticket twice (cold/warm), prints latencies + GPU memory.
  3. exec MBERT_LOAD: loads answerdotai/ModernBERT-base as sequence
     classification, runs one batch of 8, prints per-example latency + memory.

Measured 2026-10-04 on parsec (Tesla T4, torch 2.11.0+cu130): see RESULTS.md.
"""
import os, subprocess, sys, time

STEP = os.environ.get("SPIKE_STEP", "LAUNCH")

if STEP == "LAUNCH":
    r = subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/jaredpalmer/kev.git", "/content/kev"],
                       capture_output=True, text=True, timeout=300)
    print("clone rc:", r.returncode)
    r = subprocess.run([sys.executable, "-m", "pip", "install",
                        "--target=/content/pylibs", "--upgrade", "torchao"],
                       capture_output=True, text=True, timeout=600)
    print("torchao install rc:", r.returncode, r.stdout[-300:], r.stderr[-300:])
    env = dict(os.environ, PYTHONPATH="/content/kev:/content/pylibs")
    log = open("/content/kevserve2.log", "w")
    p = subprocess.Popen([sys.executable, "-m", "kev.serve",
                          "--run", "jaredpalmer/kev-0.8b", "--port", "8009"],
                         env=env, stdout=log, stderr=subprocess.STDOUT,
                         cwd="/content/kev", start_new_session=True)
    print(f"launched pid={p.pid} at {time.time()}")

elif STEP == "POLL_TICKET":
    import json, urllib.request
    t0 = time.time()
    up = False
    while time.time() - t0 < 240:
        try:
            body = urllib.request.urlopen("http://127.0.0.1:8009/v1/models",
                                          timeout=8).read().decode()
            print("PORT8009 UP after %.0fs: %s" % (time.time() - t0, body[:300]))
            up = True
            break
        except Exception:
            time.sleep(10)
    if not up:
        print("SERVER NOT UP; tail:", open("/content/kevserve2.log").read()[-2000:])
        sys.exit(1)
    ticket = {"state": "Shoes arrived two weeks late and in the wrong size. "
                       "Also I see two charges on my card.",
              "model": "kev-latest",
              "questions": {
                  "department": {"type": "choice",
                                 "instructions": "Which team should handle this?",
                                 "criteria": {"shipping": "delivery, timing, items",
                                              "billing": "charges, refunds",
                                              "support": "how-to, general help"}},
                  "abstain_check": {"type": "noul",
                                     "instructions": "Abstain if unclear who handles this."}}}
    for tag in ("COLD", "WARM"):
        t1 = time.time()
        req = urllib.request.Request("http://127.0.0.1:8009/v1/systemone",
                                     data=json.dumps(ticket).encode(),
                                     headers={"content-type": "application/json"})
        print(tag, "dt=%.2fs" % (time.time() - t1),
              urllib.request.urlopen(req, timeout=120).read().decode())
    r = subprocess.run(["nvidia-smi",
                        "--query-gpu=memory.used,memory.total",
                        "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=30)
    print("gpu_used_MiB:", r.stdout.strip())

elif STEP == "MBERT_LOAD":
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    t1 = time.time()
    model = AutoModelForSequenceClassification.from_pretrained(
        "answerdotai/ModernBERT-base", num_labels=2).to("cuda").eval()
    t2 = time.time()
    print("tokenizer_load_s=%.1f model_load_s=%.1f" % (t1 - t0, t2 - t1))
    texts = ["This product arrived broken and late."] * 8
    enc = tok(texts, padding=True, truncation=True, max_length=128,
              return_tensors="pt").to("cuda")
    torch.cuda.synchronize(); t3 = time.time()
    with torch.no_grad():
        out = model(**enc).logits
    torch.cuda.synchronize(); t4 = time.time()
    print("batch8_s=%.3f per_example_ms=%.1f" % (t4 - t3, (t4 - t3) / 8 * 1000))
    print("probs:", torch.softmax(out, -1).tolist())
    print("peak_alloc_MiB:", torch.cuda.max_memory_allocated() / 2**20)
