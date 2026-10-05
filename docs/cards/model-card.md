# Model Card — PARSEC detection head (ModernBERT rung)

Status: draft packaging artefact (lane J08-packaging, 2026-10-04/05). Weights are
produced by the experiments lane; this card describes them so release needs no
prose rewrite. No weights are uploaded by this lane.

## Model Details

- **Model name:** PARSEC-ModerBERT detection head (working name for the rung-B head).
- **Base encoder:** `answerdotai/ModernBERT-base` (Apache-2.0, 149 M params; verified
  sha `8949b909…` per `docs/RESULTS.md` §3). Source: `docs/RESULTS.md:41`.
- **Head:** binary sequence-classification head (`num_labels=2`), fine-tuned on the
  PARSEC fit partition (2750 rows, all 5 slice attacks). Source: `docs/RESULTS.md:40-44`.
- **Fitting recipe (measured):** 3 epochs, lr 2e-5, max_len 512, train batch 16
  (batch 64 OOMs on the T4 — documented deviation), inference batch 64, fp16, grad OFF.
  Seeds 42 / 1337 / 2026 (three reps). Source: `docs/RESULTS.md:40-44`.
- **Calibration post-fit:** single temperature `T` fitted on the held-out calib split
  only (golden-section on log T in [log 0.05, log 20]), applied to eval logits.
  Measured T: 1.98 (seed42) / 1.70 (seed1337) / 1.35 (seed2026).
  Source: `results/summary.json` entries `mbert/*/temperature`.
- **Abstention mechanism:** split-conformal prediction sets, alpha = 0.1,
  nonconformity `s = 1 − p_y`, abstain iff `|C(x)| != 1`; plus confidence-based
  selective risk/coverage at fixed FPR. Estimators: `src/parsec/conformal.py`,
  `src/parsec/metrics.py`. Contract: `PREREGISTRATION.md` §2.3–2.4.
- **Version / revision:** weights pinned by the experiments lane in `results/`
  (`results/mbert_probs_seed{42,1337,2026}.json` are the scored outputs, not the
  weights). This card does not invent a version string for weights it did not produce.
- **License:** Apache-2.0 (repository `LICENSE`; base encoder Apache-2.0).
- **Contact / citation:** see `CITATION.cff` (Mabansag, PARSEC 0.1.0).

### Related (scored, not released by this project)

- `jaredpalmer/kev-0.8b` (Apache-2.0 LoRA + `head.pt` on `Qwen/Qwen3.5-0.8B-Base`),
  evaluated zero-shot as rung A (3 instruction wordings v0/v1/v2, no fitting).
  Measured serving facts: 4221 MiB GPU at rest on a T4 (4231 MiB after tickets),
  cold 295.0 ms / warm 95.5 ms server-side, pointer temperature 2.35, deterministic
  repeat output (choice 0.6421/0.1934/0.1645, noul 0.4319 on the spike ticket).
  Source: `spike/RESULTS.md:4-7,61-63`. Not a PARSEC release; cited as the
  comparison rung only.

## Intended Use

- **Intended:** research measurement of two deployability properties of a text
  detector — (1) whether its probabilities are calibrated and (2) whether its
  abstention mechanism degrades more slowly than point accuracy — under paraphrase
  stress at a matched 1% false-positive rate. The head is instrumentation for that
  measurement, per `PREREGISTRATION.md` §1.
- **In scope:** scoring open-corpus text in the evaluated slice regime (English
  `abstracts` domain) with temperature scaling and conformal abstention applied as
  documented, reporting ECE/Brier/selective-risk with bootstrap uncertainty.
- **Out of scope:** any deployment decision (blocking, flagging, penalising text)
  on the basis of this head's scores; any use on closed generators, non-English
  text, or domains outside the slice (see Limitations); any use without the
  temperature + abstention wrapper — raw logits are not the evaluated artefact.

## Training Data

- Derived slice of `liamdugan/raid` (MIT, revision
  `865cac74188466cb0c3b7574a10204007b57a459`), streamed `raid/train`, leading-800
  rows for each of 5 conditions (`none`, `synonym`, `paraphrase`, `homoglyph`,
  `number`) → 4000 rows (`results/parsec_slice.parquet`,
  sha256 `50f8b6df…eb666a7`). Group-aware partition by `source_id`, seed 1337:
  fit 2750 rows (345 groups), calib 660 (74), eval 590 (74).
  Source: `docs/RESULTS.md:22-36`, `configs/base_corpus.yaml:16-20`.
- Slice limits inherited by the head: stream-ordered leading rows cover only domain
  `abstracts` and generators `human`/`llama-chat`; eval is 590 rows (~118/attack).
  Source: `docs/RESULTS.md:33-36`.
- `raid_test` (unlabeled holdout) was not touched for fitting or thresholds.
  Source: `docs/RESULTS.md:105-106`.

## Metrics (measured, temperature-scaled eval; bootstrap 1000 resamples, seed 4242)

Full numbers: `results/summary.json` (6 run summaries), `results/by_cell.json`
(72 cells). Headlines below; CIs are 95% percentile bootstrap.

| rep | T | ECE_db (95% CI, B=15) | Brier | risk@1%FPR | TPR@1%FPR | conformal cov / abst |
|---|---|---|---|---|---|---|
| seed42 | 1.98 | 0.0255 (0.0168–0.0349) | 0.0140 | 0.0051 | 1.000 | 0.897 / 0.103 |
| seed1337 | 1.70 | 0.0681 (0.0551–0.0812) | 0.0321 | 0.0051 | 1.000 | 0.903 / 0.075 |
| seed2026 | 1.35 | 0.0043 (0.0021–0.0068) | 0.0009 | 0.0051 | 1.000 | 0.917 / 0.083 |

- Murphy identity `Brier == reliability − resolution + uncertainty` holds to
  ≤4e-18 in all 72 cells. Source: `docs/RESULTS.md:73-74`.
- Paraphrase stress (per-attack cells): paraphrase ECE 0.02–0.23 / Brier 0.005–0.141
  vs `none` ECE ~0.003 / Brier ~0.0001 — calibration degrades under paraphrase while
  selective risk@1%FPR stays ≤0.017. Paired-bootstrap risk-difference CIs are wide
  (±~0.12, n≈118/attack) and include 0. Source: `docs/RESULTS.md:75-78,99-100`.
- Ranking metrics (secondary, comparability only): AUROC ≈ 1.0, AUPRC ≈ 1.0 on
  eval-all. They are not evidence of deployability (`PREREGISTRATION.md` §2.7).
- Throughput (measured loops): ModernBERT inference ~67.5 ex/s (batch 64,
  18.5 s / 1250 rows), train ~385 s/seed. Source: `docs/RESULTS.md:50-53`.

## Limitations

1. **Slice scope.** Abstracts only, one generator family, eval n=590. 1%-FPR
   operating points sit on ~74 negatives per attack; bootstrap CIs are wide and
   risk-difference tests are underpowered. Source: `docs/RESULTS.md:33-36,99-100`.
2. **Non-native-English fairness gap.** The extra-config control slice (Czech/German
   domains) was not materialised, so no fairness/robustness statement is made about
   non-native-English text — a known exposure given published FPR-disparity findings
   for detectors on non-native writing (Liang et al., entry A13 in `docs/prior-art.md`).
   Do not deploy on such text on the basis of this card.
3. **Paraphrase impossibility context.** Detection under paraphrase faces documented
   information-theoretic and empirical limits (possibility/impossibility results for
   watermarking and reliable detection under paraphrase are indexed in the prior-art
   register, entries A11–A12/B1–B4). This head absorbs lexical/channel attacks and
   degrades in calibration under paraphrase; it does not overcome those limits, and
   the paired risk-difference tests do not establish a statistically significant
   paraphrase-vs-clean gap at this n.
4. **Zero-shot transfer is negative.** The kev-0.8b rung carries no detection signal
   zero-shot (AUROC 0.40–0.49, TPR@1%FPR = 0.0, Brier ≈ uncertainty, temperature
   driven to the search cap). That is a clean negative result for zero-shot transfer,
   not evidence about kev after detection-specific fitting, which was not attempted.
   Source: `docs/RESULTS.md:110-116`.
5. **Pre-registration deviations.** Bootstrap is 1000 resamples / seed 4242 (packet;
   prereg §2.6 says 2000/seed 0); data partition seed 1337 (prereg data-split seed
   7); conformal split inherited from the same partition (prereg 11); train batch 16
   not 64 (T4 OOM). Source: `docs/RESULTS.md:71,95-97`.

## Ethics

- A detector head with measured calibration still produces false positives; at a 1%
  FPR operating point, roughly 1 in 100 human texts is flagged by construction.
  Publishing matched-FPR numbers is intended to make that cost visible, not to
  endorse flagging.
- The fairness gap (Limitation 2) means error burden on non-native-English writers
  is unmeasured here; any downstream use without measuring that burden risks
  repeating the documented disparity pattern.
- Release is code + card + slice manifests only; no personal data, no generator
  outputs beyond the RAID-derived slice already governed by the MIT corpus license.

## How to Regenerate

Estimators only (`experiments/compute_metrics.py` imports the committed
`parsec.metrics/calibration/conformal/bootstrap` API); seeds in
`configs/splits.yaml`; pass/fail gates in `PREREGISTRATION.md` §5. Test suite must
be green (`pytest` exit 0) or no downstream claim is reported (criterion F5).

<!-- PLACEHOLDER-MEASURED-TABLE-REFRESH
     The table in "Metrics" above reflects results/summary.json as of 2026-10-04
     (lane I05). The concurrent results lane may regenerate results/ artifacts.
     If it does, replace ONLY the numbers inside that table (and the CIs) with the
     regenerated values, keeping every sentence of prose unchanged, and update the
     source pointer line to the new file + date. Do not present this placeholder
     itself as a result. -->
