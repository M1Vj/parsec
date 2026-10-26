# Project journal

Use this journal with the current README, Git history and pull requests. Keep entries concise: scope, evidence, limitations and the next reproducible step.

## 2026-10-26 UTC — Binary calibration stability

[Draft PR #6](https://github.com/M1Vj/parsec/pull/6) replaces the binary negative-log-likelihood probability/log calculation with a stable logit-space formulation. Finite logits such as 40 previously produced NaN or infinity; this could contaminate temperature-fit audit fields.

Reviewed code snapshot: [4ba27079](https://github.com/M1Vj/parsec/commit/4ba27079a128a71c9e441e69fa2ca3cd652e17ca), based on ffd40b7 after PR #5. Relevant files:
- [src/parsec/calibration.py](https://github.com/M1Vj/parsec/blob/4ba27079a128a71c9e441e69fa2ca3cd652e17ca/src/parsec/calibration.py)
- [tests/test_binary_nll_stability.py](https://github.com/M1Vj/parsec/blob/4ba27079a128a71c9e441e69fa2ca3cd652e17ca/tests/test_binary_nll_stability.py)

Evidence: baseline 71 tests and candidate 88 tests passed, independently rerun. A separate numerical review passed 4,870 assertions, including 1,056 Decimal-reference cases. Recorded environment: Python 3.12.14, NumPy 2.3.5 and pytest 9.1.1. These are local results, not a hosted-CI pass or a clean packaging-install test.

Reproduce from the reviewed checkout, with supported dependencies already installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m pytest -q
```

Limits: multiclass loss, input validation, temperature-search bounds, datasets and stored research results were not changed. Empty/nonfinite inputs and extreme mean overflow are not globally resolved. No model, dataset or historical experiment was rerun.

Next: reverify the exact PR head and checks before integration; retain the separate developer-install work rather than assuming the existing environment proves installation reproducibility. PR #6 remains a reviewable draft at this checkpoint. This journal addition does not merge or deploy it.
