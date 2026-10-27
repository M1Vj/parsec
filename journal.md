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

## 2026-10-26 UTC — Finite binary-loss mean overflow

Follow-up to PR #6 head `69efcab9a80317381c48b7d56eeb7d33dcb9e21b`: individual logit-space losses were finite, but the reduction in `mean()` could still overflow. For example, logits `[1e308, 1e308]` with labels `[0, 0]` returned infinity instead of `1e308`, or raised with NumPy overflow errors enabled.

The binary branch now leaves nonfinite losses on the existing mean path. For finite losses it first attempts the original reduction and retries with maximum-normalized averaging only if that reduction overflows. This preserves ordinary/subnormal rounding and existing empty/nonfinite warning and exception behavior. Rounded `maxfloat / n` guards are deliberately avoided: actual reduction overflow also occurs at or below that boundary.

Validation: live baseline 88 tests passed; final candidate 140 tests passed, including 69 binary-stability cases. Running those 69 cases against the live baseline produced 17 intended failures and 52 passing controls. Python 3.12.14, NumPy 2.3.5, pytest 9.1.1 and PyYAML 6.0.3 were already installed. The source SHA-256 is `9a1803fd02a9c165d01161bbb525a76f6120c7f01dab2bf8a4296b4a08f1b075`. Independent review passed 66 overflow-boundary cases, 500 Decimal-reference synthetic mixtures (at most 3 ULP discrepancy), and 306 exact unchanged ordinary/subnormal/zero cases. Mixed nonfinite and empty-input warning/exception parity was also checked.

Relevant NumPy 2.3 references: [mean](https://numpy.org/doc/2.3/reference/generated/numpy.mean.html), [floating-point limits](https://numpy.org/doc/2.3/reference/generated/numpy.finfo.html), and [logaddexp](https://numpy.org/doc/2.3/reference/generated/numpy.logaddexp.html). Reproduce with the command above, or add `-o addopts= -p no:cacheprovider` to show one concise summary without writing pytest's cache.

Limits: this does not change multiclass loss, label validation, temperature fitting or scaling; extreme `logits / T` can still overflow. Normalization can underflow negligible terms and add a warning with `under="warn"`; operation under every NumPy error mode is not promised. No dependencies were installed and no model, dataset, research result or external workflow was run. Minimum-version compatibility, clean installation and hosted CI were not established.

Next: reverify the branch head before updating the existing draft PR and check that exact published commit. Preserve the separate open PR work; this checkpoint is not a merge or deployment.
