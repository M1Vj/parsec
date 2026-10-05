# PARSEC: measuring calibration and abstention of detection heads under paraphrase stress

Draft paper (lane J08-packaging, 2026-10-04/05). Design of record: PARSEC v2;
pre-registration: `PREREGISTRATION.md` (PRE-REGISTERED 2026-10-04, before any
experimental result). Prior-art register: `docs/prior-art.md` (37 entries,
identifiers live-verified 2026-10-04). Corpus record: `docs/data-card.md`.
Human-readable measured record: `docs/RESULTS.md`; machine-readable:
`results/summary.json`, `results/by_cell.json`.

## Abstract

Detection papers report accuracy and AUROC. Those numbers hide the two properties
that decide whether a detector is safe to deploy: whether its probabilities mean
anything, and whether it knows when to abstain. We measure both under paraphrase
stress at a matched 1% false-positive rate, on an open corpus
(`liamdugan/raid`, MIT, pinned revision `865cac74188466cb0c3b7574a10204007b57a459`)
with an open decision head (a fine-tuned `answerdotai/ModernBERT-base` binary
head, Apache-2.0). Estimators are pre-registered: debiased expected calibration
error (B=15), Brier score with Murphy decomposition, selective risk/coverage at
fixed FPR (primary 0.01, secondary 0.05), split-conformal abstention (alpha 0.1),
temperature scaling fitted on a held-out split, and percentile bootstrap
uncertainty on every number. On a 4000-row slice (eval n=590), the fine-tuned head
holds selective risk ≈ 0.005 at 1% FPR while its calibration degrades under
paraphrase (paraphrase-cell ECE 0.02–0.23 vs ~0.003 on clean); a zero-shot open
decision head (`jaredpalmer/kev-0.8b`) carries no detection signal (AUROC
0.40–0.49, TPR@1%FPR = 0.0) — a clean negative result for zero-shot transfer.
Risk-difference tests are underpowered at this n (CIs include 0) and are reported
as such. Scope is English abstracts, one generator family, one T4 run.

## 1. Method

**Research question** (`PREREGISTRATION.md` §1): how much paraphrase stress does a
calibrated, abstaining decision head absorb before selective risk at 1% FPR
collapses — and does abstention degrade more slowly than point accuracy?

**Estimators** (`PREREGISTRATION.md` §2; implementation `src/parsec/`):

- Debiased ECE, B=15 equal-width (Kumar-Liang-Ma; Roelofs et al.):
  `parsec.metrics.expected_calibration_error` (debias=True).
- Brier + Murphy decomposition (`reliability − resolution + uncertainty`),
  identity asserted to 1e-9 in the test suite.
- Selective risk/coverage at fixed FPR: threshold tau = most permissive score
  threshold with empirical FPR ≤ target; primary target 0.01, secondary 0.05;
  risk-coverage curve at coverage 0.5–1.0.
- Split-conformal sets, alpha 0.1, score `s = 1 − p_y`, finite-sample threshold;
  abstain iff `|C(x)| != 1`.
- Temperature scaling (Guo et al. 2017) fitted on the held-out calib split only;
  fitting on eval is forbidden.
- Percentile bootstrap CIs on every headline number (run values: 1000 resamples,
  seed 4242 — deviation from the pre-registered 2000/seed 0, recorded in
  `docs/RESULTS.md` §4).
- AUPRC/AUROC reported for comparability only; not evidence of deployability.

**Data** (`configs/base_corpus.yaml`, `docs/data-card.md`): 4000-row streamed
slice of RAID `raid/train` (5 conditions × leading-800 rows), group-aware
partition by `source_id`, seed 1337 → fit 2750 / calib 660 / eval 590.
Two rungs: (B) fine-tuned ModernBERT head (3 epochs, lr 2e-5, max_len 512,
batch 16 — batch 64 OOMs on the T4 — seeds 42/1337/2026); (A) kev-0.8b zero-shot
(3 instruction wordings, no fitting). Compute: Colab Tesla T4 (15360 MiB;
torch reports 14912.7 MiB), Python 3.13.15, torch 2.11.0+cu130; spend ~1.9 h
wall ≈ 2.3 compute units at 1.19 u/h (wall measured, units derived).
Runbook: campaign COLAB-RUNBOOK (rent-per-job, `--keep`, per-file download,
always stop own session).

**Statistical tests** (alpha = 0.05; `PREREGISTRATION.md` §4): (1) bootstrap CI
on debiased ECE; (2) paired bootstrap CI on paraphrase-vs-clean difference at
matched FPR; (3) one-sided CI on selective-risk gain from abstention;
(4) conformal coverage within [0.87, 0.95] for alpha = 0.1.
**Falsification gates** (`PREREGISTRATION.md` §5): F1 ECE ≤ 0.05; F2 paraphrase
risk rise ≤ 0.10; F3 coverage in band; F4 abstention slope < accuracy slope;
F5 test suite green — else the corresponding claim is withheld or reported
negative.

**Compositional contribution sentence** (the only novelty sentence this draft
uses; `docs/novelty-claim.md` §1): against the 37-record prior-art index, no
index record does all of these together on an open corpus with an open decision
head — debiased ECE + Brier decomposition + selective risk at a matched 1% FPR
+ split-conformal abstention, measured under paraphrase stress. The index shows
each component in isolation (calibration foundations D1–D8; abstention machinery
C1–C5, closest joint case Fisch et al. C5 on images/lung-cancer-risk, not text;
matched-FPR reporting A11/A13/A14/B1; paraphrase studies A5/A11/A12/A15) but no
record combining them for detection under paraphrase.

## 2. Expected results (hypothesis — not a claim)

Written as the pre-registered hypothesis; the measured record is `docs/RESULTS.md`.

- H1: temperature-scaled debiased ECE on clean eval ≤ 0.05 (gate F1).
- H2: paraphrase raises selective risk@1%FPR by ≤ 0.10 in absolute terms; the
  predicted pattern is degradation concentrated in calibration (ECE/Brier) with
  risk moving less (gate F2/F4).
- H3: conformal marginal coverage on paraphrased held-out data in [0.87, 0.95]
  (gate F3), with mean set size and abstention rate reported alongside — validity
  without informativeness is an honest negative, not a pass.
- H4 (negative control built into the design): a zero-shot open decision head
  without detection fitting is expected to carry little or no signal; whatever it
  shows bounds the "transfer for free" interpretation.

## 3. Measured summary (pointer — numbers live in `docs/RESULTS.md`)

- mbert rung (temperature-scaled): ECE_db 0.0255 / 0.0681 / 0.0043, Brier
  0.0140 / 0.0321 / 0.0009, risk@1%FPR 0.0051 (all reps), TPR@1%FPR 1.0,
  conformal coverage 0.897–0.917. Paraphrase cells: ECE 0.02–0.23 vs ~0.003 clean;
  risk stays ≤0.017; paired risk-difference CIs include 0 (underpowered, n≈118/attack).
- kev rung: ECE ~0.09–0.11, Brier ~0.245 (≈ uncertainty), risk@1%FPR 0.378,
  TPR@1%FPR 0.0, AUROC 0.40–0.49; conformal coverage 0.946–0.966 but vacuous
  (mean set size ~1.8, abstention 0.79–0.90). Clean negative for zero-shot transfer.
- Every number traces to `results/summary.json` / `results/by_cell.json`; the
  per-number source map is `docs/RESULTS.md` §7-equivalent traceability block.

<!-- PLACEHOLDER-MEASURED-TABLE
     The concurrent results lane may regenerate results/summary.json and
     results/by_cell.json. When it does, update the §3 bullets to the new values
     (keeping the hypothesis wording of §2 untouched) and re-check the H1–H4
     accounting. This placeholder is not a result. -->

## 4. Limitations

1. **Slice scope:** English abstracts, one generator family, eval n=590
   (~118/attack; ~74 negatives per attack at 1% FPR). CIs are wide; H2's
   risk-difference test is underpowered.
2. **Non-native-English fairness gap:** the Czech/German control slice was not
   materialised, so nothing is said about error burden on non-native-English
   writers — against a published literature of FPR disparity on exactly that
   population (prior-art A13). This is the principal ethical limit on any
   downstream use.
3. **Paraphrase impossibility context:** the literature contains both empirical
   collapse results (e.g. DetectGPT 70.3%→4.6% at 1% FPR under recursive
   paraphrase, A11) and possibility/impossibility theory for watermarking and
   reliable detection under paraphrase (B1–B4, A12). Our finding (calibration
   degrades, risk holds on this slice) is a measurement inside those bounds, not
   an escape from them.
4. **Pre-registration deviations:** bootstrap 1000/seed-4242 (prereg 2000/seed-0);
   partition seed 1337 (prereg 7); conformal split inherited (prereg 11); train
   batch 16 (spec 64, T4 OOM); control slice not materialised; blind set unused
   (correctly). Each is recorded in `docs/RESULTS.md` §5/§7.
5. **Claim scope:** the compositional sentence (§1) is tested exactly as far as
   the slice reaches — no further (`docs/RESULTS.md` §6).

## 5. Explicitly not claimed

Per `PREREGISTRATION.md` §6 (binding): (1) no accuracy/AUROC superiority over any
leaderboard; (2) no watermarking, provenance-standard, router, or
generator-fingerprinting claim; (3) no claim about closed generators outside the
evaluated open corpus; (4) no claim that head weights transfer across encoders
(robustness is a property of the measurement, re-fit per encoder); (5) no
fairness/demographic claim. Additionally per `docs/novelty-claim.md` §2, this
draft uses neither of the two reviewed-and-rejected framings: it does not say
that no System-One-style decision model existed before, and it does not say that
calibration was absent from every adjacent literature — the true statement is
narrower (no index record combines ECE/Brier with abstention at matched FPR
under paraphrase for detection), and only that sentence appears above.

## References (selected; full register `docs/prior-art.md`)

Guo et al. 2017 (temperature scaling / ECE); Kumar-Liang-Ma 2019 + Roelofs et al.
2022 (debiased ECE); Murphy 1973; Brier 1950; Gneiting & Raftery 2007; Vovk et al.
2005; Angelopoulos & Bates 2021; Geifman et al. 2019 (SelectiveNet); Fisch et al.
2022 (selective calibration); Dugan et al. 2024 (RAID, arXiv:2405.07940);
Mitchell et al. 2023 (DetectGPT, arXiv:2301.11305); Sadasivan et al. 2023
(arXiv:2303.11156); Liang et al. 2023 (FPR disparity);
Kirchenbauer et al. 2023 (watermark, arXiv:2301.10226).
