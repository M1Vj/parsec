# I03-spike RESULTS — measured on live Colab session `parsec`, 2026-10-04

Session (verified by exec, 11:34 UTC): Tesla T4, 15360 MiB (torch reports
14912.7 MiB total), Python 3.13.15, torch 2.11.0+cu130, CUDA available,
transformers 5.17.0, peft 0.21.0, accelerate 1.15.0, datasets 4.8.5.
Session was LOST at ~12:26 UTC (kernel 404s, CLI state pruned) before the
throughput loop and ModernBERT inference numbers completed. Root owns the
session; no new session was created. Items marked [LOST] need a re-run.

## Spike 1 — decision-model stack loads? YES (kev arm)

Identifier tried: `jaredpalmer/kev-0.8b` (Apache-2.0 adapter + head.pt on base
`Qwen/Qwen3.5-0.8B-Base`), served by the repo's own code at
`github.com/jaredpalmer/kev` (`python -m kev.serve --run
jaredpalmer/kev-0.8b --port 8009`).

| # | Number | Command / how |
|---|---|---|
| 1 | GPU: Tesla T4, 15360 MiB; torch 2.11.0+cu130, CUDA True | probe_gpu.py via `colab exec -s parsec` |
| 2 | First load: **NO** — `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported` (peft 0.21.0 `tuners/lora/torchao.py:160` → `import_utils.py:153`) | kev.serve stdout in `/content/kevserve.log` |
| 3 | Fix (isolated, shared env untouched): `pip install --target=/content/pylibs --upgrade torchao` → torchao **0.18.0**, imports cleanly beside torch 2.11; server launched with `PYTHONPATH=/content/kev:/content/pylibs` | probe_torchao.py / launch log |
| 4 | Second load: **YES** — `serving jaredpalmer/kev-0.8b (...) on cuda via torch (bfloat16)`, temp **2.35**; 9 hub files fetched in ~2 s; `/v1/models`: `Kev pointer head on Qwen/Qwen3.5-0.8B-Base` | `/content/kevserve2.log` + `GET /v1/models` |
| 5 | Typed probabilities returned: choice `shipping 0.6421 / billing 0.1934 / support 0.1645` (confidence 0.4632), noul abstention **0.4319**; identical on repeat (deterministic) | `POST /v1/systemone` ticket in RESULTS §raw |
| 6 | Latency: **cold 295.0 ms** server-side (0.31 s round trip), **warm 95.5 ms** (0.10 s round trip); 72 input + 88 output tokens | same ticket, back-to-back |
| 7 | GPU: **4221 MiB at serve, 4231 MiB after tickets** of 15360 MiB (~27%) | nvidia-smi via exec |
| 8 | Serving notes: fused Qwen3.5 kernels OFF, cuda_graphs captured 0, causal_conv1d + chunk_gated_delta_rule on reference fallback impls (faster kernels installable) | server log |

## Spike 1 — ModernBERT fallback rung: load YES, inference numbers [LOST]

Identifier tried: `answerdotai/ModernBERT-base` (Apache-2.0, 149 M params) as
`AutoModelForSequenceClassification(num_labels=2)`.

| # | Number | Command / how |
|---|---|---|
| 9 | Tokenizer load **12.8 s**, model load **5.4 s**, 599 MB `model.safetensors` (~90 MB/s); classifier head MISSING (expected — fresh head); GPU **4231 → 4797 MiB** (+566 MB alongside live kev server) | probe_mbert_bench.py via exec |
| 10 | Per-example latency, batch-8 throughput, output probs: **[LOST]** — script crashed on a `dict(tensor.shape)` typo before inference; fixed rerun hung in-kernel; detached rerun launched (pid 20817) but session died before the result was polled | — |

## Spike 2 — throughput: PARTIAL

| # | Number | Command / how |
|---|---|---|
| 11 | kev-0.8b single-ticket: 0.31 s cold / 0.10 s warm (§raw) → ≈3–10 ex/s at batch 1 (single samples, not a loop mean) | POLL_TICKET step |
| 12 | 20-ticket loop mean, ModernBERT infer + fine-tune steps/sec: **[LOST]** — `spike/p0_throughput.py` is written and ready; needs a live session | — |
| 13 | Lane CU: session wall 11:34→12:26 UTC ≈ **52 min × 1.19 u/h (T4) ≈ 1.0 CU** — wall measured via local epoch files, CU derived from the measured T4 rate | `serve_start/end_epoch.txt` + rate |

## Spike 3 — prior art: DONE, see `spike/p0_prior_art.md`

Closest neighbours: 2602.08031 (score calibration under paraphrase),
2606.14060 (calibrated GP probabilities + abstention on OOD),
2505.05084 (conformal FPR bounding + RealDet). Combined ECE+Brier+selective
risk+abstention at matched FPR under paraphrase with an open decision head:
not found as a package. "First ever" universally: NOT supported.

## Raw outputs (pasted)

GPU probe:
`torch: 2.11.0+cu130 cuda_avail: True / device: Tesla T4 / mem_total_MiB:
14912.7 / nvidia-smi: Tesla T4, 15360 MiB, 343 MiB, 580.82.07`

kev ticket COLD `dt=0.31s`:
`{"model":"kev-latest","answers":{"department":{"type":"choice","choice":"shipping","confidence":0.4632,"probabilities":{"shipping":0.6421,"billing":0.1934,"support":0.1645}},"abstain_check":{"type":"noul","noul":0.4319}},"usage":{"input_tokens":72,"output_tokens":88},"latency_ms":295.0}`

kev ticket WARM `dt=0.10s`: identical answers, `"latency_ms":95.5`.

`colab ls -s parsec` (11:34, session live): `.config/ sample_data/`
`colab ls` (12:27, after loss): `No active sessions found` / `Session 'parsec' not found`.
No session was created, stopped, or reconfigured by this lane.
