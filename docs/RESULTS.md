# PARSEC results — human-readable measured record (lane J08-packaging, 2026-10-04/05)

Status: MEASURED where numbers appear; PLACEHOLDER where marked. Design of
record: `PREREGISTRATION.md` (PRE-REGISTERED 2026-10-04, before any result).
Compositional sentence tested: `docs/novelty-claim.md` §1 — not restated more
strongly here. Machine-readable: `results/summary.json` (6 run summaries),
`results/by_cell.json` (72 cells).

<!-- PLACEHOLDER-MEASURED-TABLE
     Block reserved for the concurrent results lane's refresh. If that lane
     regenerates results/summary.json or results/by_cell.json after this file was
     written, paste the new headline table between PLACEHOLDER-MEASURED-TABLE-START
     and PLACEHOLDER-MEASURED-TABLE-END (keeping §1–§7 prose untouched), then
     delete this comment. Until filled, the tables in §3 below — transcribed from
     the on-disk results/ at packaging time — are the record. Nothing in this
     file is a projection: every number cites its source file and line. -->
<!-- PLACEHOLDER-MEASURED-TABLE-START -->
<!-- (empty: fill only from a regenerated results/; never invent values) -->
<!-- PLACEHOLDER-MEASURED-TABLE-END -->

## 1. Session and compute (measured)

- BEFORE/AFTER: Colab Tesla T4, 15360 MiB (torch reports 14912.7 MiB),
  Python 3.13.15, torch 2.11.0+cu130, transformers 5.17.0 / peft 0.21.0 /
  accelerate 1.15.0 / datasets 4.8.5; ~71 GB free on `/content`.
  Source: `spike/RESULTS.md` ll.3–8; lane re-probe in `docs/RESULTS.md` (prior
  revision) §1. Session lost twice (kernel 404s); work serialised, one GPU job
  at a time.
- Serving rung (kev-0.8b, Apache-2.0 LoRA + head.pt on `Qwen/Qwen3.5-0.8B-Base`,
  via its own `kev.serve`, torchao 0.18.0 side-install): 4221 MiB at rest
  (4231 after tickets), cold 295.0 ms / warm 95.5 ms server-side, temperature
  2.35, deterministic repeat output (choice 0.6421/0.1934/0.1645, noul 0.4319).
  Source: `spike/RESULTS.md` ll.12–27, 60–63.
- Spend (this campaign's measured lane): ~1.9 h wall on T4 × 1.19 u/h ≈
  **2.3 compute units** of the 60 CU budget (wall measured, units derived).
  Spike lane earlier: ~52 min ≈ 1.0 CU. Data moved: ~3 MB slice + ~2.5 GB model
  weights (weights are not data; under the 400 MB data cap).
  Source: prior `docs/RESULTS.md` §1; `spike/RESULTS.md` l.44; rate from campaign
  COLAB-RUNBOOK §7.

## 2. Data: the slice that was actually measured

- Corpus verified via API before use: `liamdugan/raid`, revision
  `865cac74188466cb0c3b7574a10204007b57a459` (matches `configs/base_corpus.yaml`
  ll.16–20), licence MIT (`configs/base_corpus.yaml` l.14), configs
  `raid` (train/extra, 11 labelled columns) + `raid_test` (2-column unlabeled
  holdout, never touched). Source: `docs/data-card.md` ll.9–20.
- Slice: streamed `raid/train`, 5 conditions (`none`, `synonym`, `paraphrase`,
  `homoglyph`, `number`) × leading-800 rows → 4000 rows
  (`results/parsec_slice.parquet`); group-aware partition by `source_id`,
  seed 1337: fit 2750 (345 groups) / calib 660 (74) / eval 590 (74).
  Source: prior `docs/RESULTS.md` §2; manifests `results/manifest_p1.json`,
  `results/calibration_eval_manifest.json`.
- Honest limits: stream-ordered slice covers domain `abstracts` and generators
  `human`/`llama-chat` only; eval 590 rows (~118/attack, ~74 negatives/attack),
  so 1%-FPR points and risk-difference tests are wide/underpowered; the
  extra-config non-native control slice was not materialised; blind set unused
  (correctly).

## 3. Headline table (temperature-scaled eval; ranking metrics scale-invariant)

Temperature fitted on calib only (golden-section; never on eval). Bootstrap is
1000 resamples / seed 4242 — a recorded deviation from prereg §2.6 (2000/seed 0).
Source of every cell: `results/summary.json`.

| rung/rep | T | NLL calib | ECE_db (95% CI, B=15) | Brier | risk@1%FPR | TPR@1%FPR | conformal cov / abst |
|---|---|---|---|---|---|---|---|
| mbert/42 | 1.98 | 0.080→0.060 | 0.0255 (0.0168–0.0349) | 0.0140 | 0.0051 | 1.000 | 0.897 / 0.103 |
| mbert/1337 | 1.70 | 0.165→0.140 | 0.0681 (0.0551–0.0812) | 0.0321 | 0.0051 | 1.000 | 0.903 / 0.075 |
| mbert/2026 | 1.35 | 0.016→0.015 | 0.0043 (0.0021–0.0068) | 0.0009 | 0.0051 | 1.000 | 0.917 / 0.083 |
| kev/v0 | 16.5 | 0.918→0.692 | 0.1028 (0.0620–0.1408) | 0.2458 | 0.3780 | 0.000 | 0.946 / 0.808 |
| kev/v1 | 13.2 | 0.960→0.691 | 0.0924 (0.0479–0.1313) | 0.2440 | 0.3780 | 0.000 | 0.966 / 0.785 |
| kev/v2 | 20.0 (cap) | 0.991→0.693 | 0.1066 (0.0689–0.1460) | 0.2466 | 0.3780 | 0.000 | 0.954 / 0.897 |

- Murphy identity `Brier == reliability − resolution + uncertainty` holds to
  ≤4e-18 in all 72 cells (`results/by_cell.json`).
- Paraphrase stress (per-attack cells, `results/by_cell.json`): mbert paraphrase
  ECE 0.02–0.23 / Brier 0.005–0.141 vs `none` ≈ 0.003 / ≈ 0.0001 — calibration
  degrades while selective risk@1%FPR stays ≤0.017. kev shows no paraphrase
  gradient (AUROC 0.40–0.49, TPR@1%FPR = 0.0 — ranking inverted/flat).
- Throughput (measured loops): ModernBERT infer ~67.5 ex/s (batch 64);
  kev serve ~3.1 ex/s (batch-1 tickets, mean ~321 ms, p50 ~235 ms).
  Source: `results/mbert_throughput.json`, `results/kev_throughput.json`.
- Reproducibility re-run: 6 calib rows × 3 wordings re-queried → bit-exact
  (max |Δp| = 0.0). Source: prior `docs/RESULTS.md` §3.

## 4. Pre-registration accounting (`PREREGISTRATION.md` §2–§4)

- §2.1 ECE debiased B=15: YES. §2.2 Brier + Murphy: YES (asserted per cell).
  §2.3 selective risk/coverage at 0.01 + 0.05 with most-permissive tau: YES;
  at FPR points coverage is 1.0 (threshold classifies; abstention from curve +
  conformal sets) — estimator behaviour, reported as measured. §2.4 conformal
  α=0.1: YES — mbert coverage 0.897–0.917 (mean set ~0.9), kev 0.946–0.966
  (valid but vacuous: mean set ~1.8, abstention 0.79–0.90). §2.5 temperature on
  calib only: YES. §2.6 bootstrap CIs: YES with the 1000/4242 deviation.
  §2.7 AUPRC/AUROC secondary: YES (mbert ≈ 1.0; kev 0.40–0.49).
- §3 seeds: partition 1337 (prereg 7 — deviation), conformal split inherited
  (prereg 11 — deviation), bootstrap 4242×1000 (prereg 0×2000 — deviation),
  B=15, α=0.1, FPR {0.01, 0.05} held.
- §4 tests (α=0.05): (1) mbert ECE CIs exclude 0 → miscalibrated-but-small;
  (2) paraphrase-vs-none paired CIs on risk/TPR include 0 (underpowered);
  degradation visible in ECE/Brier, not established in risk at this n;
  (3) abstention value: mbert risk@0.8 ≈ 0.0–0.006 vs @1.0 = 0.005 — no
  significant gain (already near-perfect); kev abstention does not reduce risk;
  (4) conformal validity: both rungs cover nominal 0.9 — VALID (kev's sets honest
  but uninformative).
- Falsification gates (§5): F1 mixed across reps (0.0255/0.0681/0.0043 vs ≤0.05);
  F2 holds on point estimates, unestablished under CI; F3 VALID both rungs;
  F4 not established (risk near floor); F5 green at write time (41 passed).

## 5. Deviations from pre-registration (binding record)

Bootstrap 1000/seed-4242 (prereg §2.6: 2000/seed-0); data partition seed 1337
(prereg §3: 7); conformal split inherited from same partition (prereg §3: 11);
train batch 16 not 64 (T4 OOM, documented failures kept in lane log; inference
batch 64 as specified); non-native control slice not materialised; blind
`raid_test` correctly unused. None alters the estimators, which are exactly the
pre-registered ones.

## 6. What the numbers mean (and do not)

- The fine-tuned open head absorbs lexical/channel attacks and degrades *in
  calibration, not in accuracy*, under paraphrase — the thesis's predicted
  pattern, with n≈118/attack leaving risk-difference tests underpowered.
- kev-0.8b does NOT transfer zero-shot to detection: majority-class accuracy,
  inverted ranking, Brier ≈ uncertainty, temperature at cap. A clean negative
  for zero-shot transfer, not evidence about kev after detection-specific
  fitting (not attempted).
- Scope: abstracts only, one generator family, one T4, eval n=590. The
  compositional sentence is tested exactly as far as this slice reaches — no
  further.

## 7. Traceability (per-number source map)

- `results/parsec_slice.parquet` → `results/partition.json` →
  `results/{mbert_probs_seed42,mbert_probs_seed1337,mbert_probs_seed2026,kev_probs_v0,kev_probs_v1,kev_probs_v2}.json`
  → `results/{summary,by_cell}.json` via `experiments/compute_metrics.py`
  (imports only committed `parsec.metrics/calibration/conformal/bootstrap` API).
- §3 table rows ← `results/summary.json` fields `temperature`, `eval_all_tscaled`
  (`ece_debiased`, `brier`, CIs), `sel_fpr01` (`risk`, `tpr`), `conformal`
  (`marginal_coverage`, `abstention_rate`).
- Further: §1 serving numbers ← `spike/RESULTS.md` ll.17–27, 60–63. §1 env row ←
  `spike/RESULTS.md` ll.3–8 + campaign COLAB-RUNBOOK §§4–5,7.
- Test suite: green at write time (gate F5); re-run `python -m pytest`.
