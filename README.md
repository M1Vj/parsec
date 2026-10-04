# PARSEC — Paraphrase-Resilient, Abstaining, Calibrated decision heads for machine-generated text

Thesis in one sentence: the detection literature reports accuracy and AUROC,
which hides the only two properties that decide whether a detector is safe to
deploy — whether its probabilities mean anything and whether it knows when to
shut up. PARSEC measures those two properties under paraphrase attack, at
matched false-positive rate, on an open corpus, with an open (Apache-2.0)
System-One-style decision head that can abstain.

This repository currently holds the **measurement library, test suite, and
pre-registration**. The headline contribution is the measurement, not the
weights: everything upstream of the stress finding is instrumentation.

## What lives here (lane I01)

| Path | Contents |
|---|---|
| `src/parsec/metrics.py` | debiased ECE, Brier + Murphy decomposition, selective risk/coverage at fixed FPR, risk-coverage curves, AUPRC/AUROC |
| `src/parsec/calibration.py` | temperature scaling fitted on a held-out split (Guo et al. 2017) |
| `src/parsec/conformal.py` | split-conformal prediction sets with finite-sample coverage guarantee |
| `src/parsec/bootstrap.py` | percentile bootstrap CIs (`n_resamples=2000`, `seed=0`) |
| `tests/` | real unit + property-style tests (no stubs) |
| `PREREGISTRATION.md` | research question, exact estimators, seeds, tests, FPR points, falsification criteria, non-claims |
| `ENVIRONMENT.lock` | pinned runtime environment |

Downstream lanes (data corpus, head training, Colab run) build on this API;
see `PREREGISTRATION.md` §2 for the estimator contracts they must call.

## Install

Requires Python ≥ 3.10 and `numpy` only (tests need `pytest`):

```bash
python -m pip install -e ".[dev]"   # or: pip install numpy && pip install pytest
python -m pytest
```

## Minimal usage

```python
import numpy as np
from parsec.metrics import expected_calibration_error, selective_risk_coverage
from parsec.calibration import fit_temperature, calibrated_proba
from parsec.conformal import nonconformity_scores, split_conformal_threshold, prediction_sets
from parsec.bootstrap import bootstrap_ci_metric

# 1. Fit temperature on a HELD-OUT split, never on eval.
fit = fit_temperature(logits_cal, y_cal)
p_eval = calibrated_proba(logits_eval, fit["temperature"])

# 2. Calibration + selective risk at the pre-registered 1% FPR point.
ece = expected_calibration_error(y_eval, p_eval[:, 1])
op = selective_risk_coverage(y_eval, p_eval[:, 1], target_fpr=0.01)

# 3. Conformal abstention at alpha = 0.1.
tau = split_conformal_threshold(nonconformity_scores(p_cal, y_cal), alpha=0.1)
sets = prediction_sets(p_eval, tau)   # abstain wherever |set| != 1

# 4. Uncertainty on every number.
lo, hi = bootstrap_ci_metric(y_eval, p_eval[:, 1], metric="ece")[:2]
```

## Regenerating results

All numbers in future reports regenerate from fixed seeds (splits 7,
conformal 11, bootstrap 0) via the estimators above; the pre-registered
pass/fail gates are in `PREREGISTRATION.md` §5.

## License

Apache-2.0 — see `LICENSE`.
