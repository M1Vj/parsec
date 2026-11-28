# Project journal

Use this journal with the current README, Git history and pull requests. Keep entries concise: scope, evidence, limitations and the next reproducible step.

## Current snapshot

Verified source at the November 28 backlog review:
[`6886b2fc`](https://github.com/M1Vj/parsec/commit/6886b2fc0a84aed146183d111fc2a2fe61881e11).
Recheck the current head and open work before starting a change.

The following work is merged, not pending integration:

- [PR #4](https://github.com/M1Vj/parsec/pull/4): fix(dev): make documented test installation self-contained; merged at [`96db5ffd`](https://github.com/M1Vj/parsec/commit/96db5ffdd062cddd39c2340f0739004ea953f275).
- [PR #1](https://github.com/M1Vj/parsec/pull/1): fix(metrics): keep predict-none thresholds above finite scores; merged at [`1d164ebd`](https://github.com/M1Vj/parsec/commit/1d164ebd5cf9b13c5ea14a0c84073f0ec10a084e).
- [PR #3](https://github.com/M1Vj/parsec/pull/3): fix(conformal): retain coverage when calibration rank is unbounded; merged at [`0dac108e`](https://github.com/M1Vj/parsec/commit/0dac108eb6c38c5d52ede7c6327170a01c9e20a1).
- [PR #6](https://github.com/M1Vj/parsec/pull/6): fix(calibration): stabilize binary NLL for saturated logits; merged at [`7b49dc92`](https://github.com/M1Vj/parsec/commit/7b49dc92815b346d3e6b80a97b89a1d69745f3d4).
- [PR #8](https://github.com/M1Vj/parsec/pull/8): fix(calibration): reject nonfinite temperature search controls; merged at [`e0a90775`](https://github.com/M1Vj/parsec/commit/e0a9077552fde5a14667d918cd3a12f78e981177).

Since the previous snapshot, these changes also merged:

- [PR #10](https://github.com/M1Vj/parsec/pull/10) groups tied scores for average precision and retains the AUROC origin; [PR #11](https://github.com/M1Vj/parsec/pull/11) rejects ambiguous report-cell keys before metrics or output.
- [PR #12](https://github.com/M1Vj/parsec/pull/12) computes multiclass NLL in log space, supplies the NumPy 1.24 AUROC fallback and adds successful CLI-process regression coverage.
- [PR #13](https://github.com/M1Vj/parsec/pull/13) streams bootstrap indices one replicate at a time, reducing index/replicate storage to O(n_rows + n_resamples), excluding callback-owned memory. Exact output parity is scoped to tested integer seeds and scalar statistics, not every NumPy version or callback.
- [PR #14](https://github.com/M1Vj/parsec/pull/14) replaces repeated FPR scans with sorted negative counts, retaining ties and scalar comparison behavior. It uses additional linear memory; no universal speedup is claimed.
- [PR #15](https://github.com/M1Vj/parsec/pull/15) validates marginal-coverage label dtype and bounds; [PR #16](https://github.com/M1Vj/parsec/pull/16) rejects Boolean and other noninteger multiclass indices in NLL/nonconformity APIs. Valid integer indices and the existing 1-D binary-label behavior remain supported.

The November 5 snapshot at [`1894aff1`](https://github.com/M1Vj/parsec/commit/1894aff1ddc9626b461f57ad3e3af266e58f668a)
recorded 419 passing tests in PR #16 on each
of Python 3.10.22 / NumPy 1.24.0 and Python 3.12.14 / NumPy 2.3.5, with independent
review. Its tested head `020caf69` and `1894aff1` have the same Git tree.
Those results apply to that tree.

- [PR #18](https://github.com/M1Vj/parsec/pull/18) normalizes calibration bin counts before arithmetic. [PR #19](https://github.com/M1Vj/parsec/pull/19) enforces schema probe byte caps before reading.
- [PR #20](https://github.com/M1Vj/parsec/pull/20) rejects nonfinite ranking scores. [PR #21](https://github.com/M1Vj/parsec/pull/21) widens low-precision coverage arithmetic.
- [PR #22](https://github.com/M1Vj/parsec/pull/22) includes offline test inputs in the source distribution. [PR #23](https://github.com/M1Vj/parsec/pull/23) adds a read-only prediction preflight.

The dated entries below describe earlier PR #6 preparation states. Their draft
and integration-next statements are historical, not the current PR state. The
merged calibration changes do not establish detector accuracy, rerun research
results, or globally resolve every input-validation and extreme-scaling case.

This journal refresh ran documentation checks only. Use each linked PR for
its own test evidence and limits.

Next: start from the merged source rather than recreating these PRs; select the
next concrete task, use the README development setup and the test command below,
and append only material outcomes. Stored research results have not been regenerated
by these fixes; do not infer changed scientific conclusions from source-test passes.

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

## 2026-10-27 UTC — Reconcile merged work

Starting source: [`e0a90775`](https://github.com/M1Vj/parsec/commit/e0a9077552fde5a14667d918cd3a12f78e981177).
Live GitHub PR records confirm the merges listed in the current snapshot.
This reconciliation updates only the journal's current view and adds this dated
outcome; all earlier dated outcome text is preserved verbatim.

Verification: read the main head, merged PR records, complete open-PR collection
(one empty page), exact-head check-run collection and untruncated source tree.
Local Python documentation checks verify historical-text preservation, balanced
fences, trailing whitespace and relative-link targets against that source tree.
No application tests or external workflows were run for this documentation-only
change; earlier test counts remain scoped to their recorded revisions/environments.

Next: recheck the source head before publication and reconcile concurrent journal
edits rather than overwriting them.

## 2026-11-05 UTC — Refresh numerical and reporting handoff

Reconciled the current snapshot with merged PRs #10–16 at `1894aff1`; preserved
all earlier dated entries verbatim. Verified merge records, the complete source
tree, open PRs and exact-head check/status collections. Documentation checks cover
history preservation, link targets, fences and whitespace. No application tests,
model or corpus runs, result regeneration, release or deployment were performed
for this refresh. Earlier validation remains scoped to its recorded revisions.

Next: recheck main and open work before the next change; use the merged fixes
rather than reopening them, and refresh evidence for the exact new revision.
