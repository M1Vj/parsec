# PARSEC pre-registration

Status: PRE-REGISTERED 2026-10-04 (before any experimental result exists).
Design of record: PARSEC v2 (`DESIGN.md` in the campaign packet).

## 1. Research question

How much paraphrase stress does a calibrated, abstaining decision head absorb
before **selective risk at 1% false-positive rate** collapses — and does the
abstention mechanism degrade more slowly than point accuracy?

## 2. Metrics (exact formula + estimator choice)

Notation: `y in {0,1}` (1 = machine-generated), `p` = P(y=1) from the head,
`n` = sample size. Fixed bin count `B = 15` everywhere binned estimators appear.

### 2.1 Expected calibration error (debiased, equal-width)

Biased binned ECE (Guo et al., ICML 2017):

    ECE = sum_b (|B_b| / n) * |acc_b - conf_b|,

with `acc_b` the empirical positive rate and `conf_b` the mean `p` in bin `b`.

Pre-registered estimator — debiased ECE (Kumar-Liang-Ma, NeurIPS 2019;
Roelofs et al., AISTATS 2022): per bin, subtract the binomial sampling
variance of the empirical accuracy before the square root,

    ECE_db = sum_b (|B_b| / n) * sqrt(max((acc_b - conf_b)^2 - acc_b*(1-acc_b)/|B_b|, 0)).

Rationale: the biased estimator is strictly positive even for a perfectly
calibrated predictor; the debiased form scores ~0 there. Estimator function:
`parsec.metrics.expected_calibration_error` with `debias=True`,
`strategy="equal-width"`, `n_bins=15`.

### 2.2 Brier score and Murphy decomposition

    Brier = mean((p - y)^2) = reliability - resolution + uncertainty,

    reliability = sum_b (|B_b|/n) (conf_b - acc_b)^2,
    resolution  = sum_b (|B_b|/n) (acc_b - base_rate)^2,
    uncertainty = base_rate * (1 - base_rate),

(Murphy 1973). Same `B = 15` equal-width bins. The identity
`Brier == reliability - resolution + uncertainty` is asserted in the test
suite to 1e-9. Estimator: `parsec.metrics.brier_score` /
`parsec.metrics.brier_decomposition`.

### 2.3 Selective risk and coverage at a fixed false-positive rate

Operating threshold `tau`: the most permissive score threshold whose empirical
FPR on the evaluation split is `<= target`:

    tau = min { t : |{i: y_i=0, p_i >= t}| / |{i: y_i=0}| <= target }.

Fixed operating points: **primary `target_fpr = 0.01`**, secondary
`target_fpr = 0.05`. Reported at each point: achieved FPR, TPR, selective
risk `= P(y_pred != y | retained)`, coverage `= P(retained)`, with abstention
by confidence `max(p, 1-p)` (retain top-`coverage` fraction). The full
risk-coverage curve (`coverage = 0.5, 0.6, ..., 1.0`) is reported alongside
the two operating points. Estimator:
`parsec.metrics.selective_risk_coverage` /
`parsec.metrics.coverage_accuracy_curve`.

### 2.4 Split-conformal prediction sets

Nonconformity score `s = 1 - p_y` (softmax-threshold score). Threshold from
the calibration split with the finite-sample correction
(Vovk et al. 2005; Angelopoulos & Bates 2021):

    tau = k-th smallest calibration score, k = ceil((n_cal + 1) * (1 - alpha)).

Prediction set `C(x) = {label: p_label >= 1 - tau}`. Guarantee claimed:
for exchangeable calibration/test data, `P(y in C(x)) >= 1 - alpha`.
Nominal level: **`alpha = 0.1`**. Abstention rule: abstain iff `|C(x)| != 1`.
Reported: marginal coverage, mean set size, abstention rate. Estimator:
`parsec.conformal.*`.

### 2.5 Temperature scaling (held-out fit only)

Single scalar `T > 0`, `p = softmax(logits / T)`, fitted by minimising NLL on
a **held-out calibration split only** (Guo et al. 2017), golden-section search
on `log T` in `[log 0.05, log 20]`. Fitting on the evaluation split is
forbidden. Estimator: `parsec.calibration.fit_temperature`.

### 2.6 Uncertainty: bootstrap confidence intervals

Percentile bootstrap (Efron 1979), **`n_resamples = 2000`, `alpha = 0.05`,
`seed = 0`**, applied to every number in 2.1–2.4. Estimator:
`parsec.bootstrap.bootstrap_ci_metric`.

### 2.7 Ranking metrics (secondary)

AUPRC by average-precision summation (Davis & Goadrich 2006) and AUROC by
tie-grouped trapezoid rule, reported for comparability only — they are NOT
evidence of deployability (see §6).

## 3. Fixed seeds and splits

| Use               | Seed / value |
|---|---|
| Data splits       | 7            |
| Conformal cal/test split | 11    |
| Bootstrap         | 0 (`n_resamples = 2000`) |
| Unit-test RNGs    | fixed per test file (0–4) |
| Bins              | `n_bins = 15`, equal-width |
| Conformal level   | `alpha = 0.1` |
| FPR operating points | 0.01 (primary), 0.05 (secondary) |

## 4. Statistical tests (alpha = 0.05)

1. Calibration: two-sided bootstrap 95% CI on debiased ECE covers 0
   (calibrated) or excludes it (miscalibrated).
2. Paraphrase degradation: paired bootstrap 95% CI on
   (metric_orig − metric_para) excludes 0 at matched FPR.
3. Abstention value: selective risk at coverage 0.8 < risk at coverage 1.0,
   one-sided bootstrap 95% CI on the difference excludes 0.
4. Conformal validity: marginal coverage on held-out data `>= 1 - alpha`
   within the pre-registered tolerance band `[0.87, 0.95]` for `alpha = 0.1`.

## 5. Falsification criteria (pass / fail)

| # | Criterion | Pass | Fail |
|---|---|---|---|
| F1 | Debiased ECE of temperature-scaled head on clean data | `<= 0.05` | `> 0.05` |
| F2 | Selective risk at 1% FPR, paraphrased vs clean | absolute rise `<= 0.10` | rise `> 0.10` |
| F3 | Conformal marginal coverage on held-out paraphrased data | in `[0.87, 0.95]` | outside |
| F4 | Abstention degrades slower than accuracy (risk slope vs error slope over paraphrase levels) | yes | no |
| F5 | Full test suite green on the reporting machine | `pytest` exit 0 | non-zero |

If F1 or F5 fails, no downstream claim is reported. If F2 fails, the headline
finding is negative ("the head does NOT absorb paraphrase stress") and is
reported as such.

## 6. Things NOT claimed (non-goals)

1. No accuracy / AUROC superiority claim (SOTA-beating is not the
   contribution and is not measured against any leaderboard).
2. No watermarking, provenance-standard, router, or generator-fingerprinting
   claim.
3. No claim about closed generators outside the evaluated open corpus.
4. No claim that the decision-head weights transfer across encoders
   (robustness is a property of the measurement, re-fit per encoder).
5. No fairness / demographic claim.

## 7. Intended novelty claim (exact narrowed wording)

> To the best of our knowledge against the 270-record prior-art index, **no
> index record does all of these together on an open corpus with an open
> decision head**: debiased ECE + Brier decomposition + selective risk at a
> matched 1% false-positive rate + split-conformal abstention, measured under
> paraphrase stress.

Two false claims this wording guards against:

- **FALSE CLAIM A — universal "first ever".** We do NOT claim the first
  calibrated (or first abstaining, or first conformal) AI-text detector in any
  absolute sense. The universal version of this claim was reviewed and did not
  survive; the claim is compositional and scoped to the cited index only.
- **FALSE CLAIM B — the weights are the contribution.** We do NOT claim the
  decision-head weights (or their accuracy / AUROC) beat the state of the art
  or prove deployability. Accuracy and AUROC hide the two properties that
  decide deployability — whether the probabilities mean anything and whether
  the head knows when to shut up. Everything upstream of the stress finding is
  instrumentation.
