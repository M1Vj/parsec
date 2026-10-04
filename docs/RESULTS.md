# PARSEC results — rendering contract (no numbers claimed yet)

Status: AWAITING PREDICTIONS, 2026-10-04 (lane I06-reporting). No evaluation
prediction files exist yet, so this file claims no result cells. When the Colab
lane produces per-example predictions, `parsec-report` renders Table 1,
`summary.json`, the two figures and this file's rendered sections. Until then,
everything below is contract, not findings. For the claim under test see
`docs/novelty-claim.md`; for the estimators and decision rules see
`PREREGISTRATION.md`.

## Rendering contract

- Inputs: one `.npz` per (rung, training regime, attack condition, seed) with
  `y_true`/`y_prob` (optionally `logits` plus a held-out `temperature`).
  Filename key: `<rung>__<regime>__<attack>__seed<N>.npz`. Full format in the
  `parsec.report` module docstring.
- Table 1: one row per 4-tuple in fixed sort order (rung, regime, attack,
  seed), with AUROC, AUPRC, debiased ECE (B=15 equal-width) + 95% CI,
  Brier, selective risk at 1% FPR + 95% CI, TPR at 1% FPR, risk at 5% FPR,
  risk at coverage 0.8, and split-conformal abstention rate — plus
  `mean(k=K)` rows averaging the available seeds per (rung, regime, attack).
- `not_run` = no prediction file for that cell; no number is ever claimed for
  such cells. `n/a` = predictions exist but the metric is undefined there
  (e.g. single-class sample); see `summary.json` `status` fields.
- Temperature is fitted on a held-out split upstream and only applied in
  reporting (`calibration.calibrated_proba`); the reporting plane never calls
  `fit_temperature` (guarded by test).
- Conformal abstention is a documented within-cell 50/50 split demonstration
  (seed 11, alpha 0.1), not the cross-split guarantee; see the module docstring.
- Deterministic: same prediction files + same params = byte-identical
  `results/table1.md`, `results/summary.json`,
  `figures/calibration_reliability.png`, `figures/selective_risk_curve.png`.

## Regenerate

`parsec-report --predictions <dir> --out results --results-md docs/RESULTS.md`
(failure modes name the offending file and key on stderr, exit 2, no
traceback). Estimator parameters, input SHAs, versions, git SHA and figure
provenance land in `results/summary.json`.

## Verification so far

Renderer proven on seeded synthetic fixtures only: `tests/test_report.py`
(17 tests: artifacts, byte-identical re-render, bin-count partition audit,
`not_run`/`n/a` semantics, all five malformed-input rejections, temperature
application path, bootstrap/conformal ranges, default 2000-resample path) and
`tests/test_cli.py` (5 tests: end-to-end with `--results-md`, clean exit-2
errors). Full suite (`python3 -m pytest`) green. No synthetic numbers are
committed as results; the demo outputs above live outside the repo.
