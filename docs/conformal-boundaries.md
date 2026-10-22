# Split-conformal calibration boundaries

`split_conformal_threshold` uses rank `ceil((n + 1) * (1 - alpha))`.
When that rank is `n + 1`, the result is positive infinity, not the largest
observed calibration score. This is the standard unbounded-quantile
convention ([Ding et al., section 1.2, page 3](https://www.stat.berkeley.edu/~ryantibs/papers/classconf.pdf#page=3)).
For example, two calibration scores cannot provide a nontrivial 90% marginal
coverage bound from their maximum; at `alpha=0.1` all labels are included.
For two or more classes this means abstaining on every test example, not
silently providing an under-covering finite threshold. The usual requirement
that calibration and test data be exchangeable still applies.

The API still requires nonempty finite calibration scores and `0 < alpha < 1`.
`prediction_sets` accepts finite thresholds or positive infinity; it rejects
NaN and negative infinity. Finite prediction-set comparisons are unchanged.
The unbounded-boundary check compares `(n + 1) * alpha < 1` using integer
arithmetic on the exact supplied float. This prevents subtraction/product
rounding from hiding an unbounded quantile. A float just below `1 / (n + 1)`
therefore remains unbounded. For example, Python's `1 / 3` is slightly below
exact one-third and produces an unbounded threshold for two calibration
scores; the next float above it produces the maximum calibration score.

Once the threshold is finite, the existing floating-point rank calculation
is unchanged. In particular, `n=9, alpha=0.3` still selects rank seven.
Applying exact-rational arithmetic to every rank would change some ordinary
decimal cutoffs; this bounded fix deliberately does not make that broader
compatibility change. It fixes the unbounded case, not every possible
finite-rank floating-point rounding edge.

## Report representation

Both `parsec.report.conformal_stats` and the conformal object written by
`experiments/compute_metrics.py` represent an unbounded threshold as:

```json
{"tau": null, "tau_unbounded": true}
```

This sentinel is JSON-safe and distinct from an undefined/skipped result.
`tau_unbounded` is present only when true. Finite thresholds keep their numeric
`tau` with no additional field. The reporting plane retains `status: "ok"`
for an unbounded result because the calculation succeeded; coverage,
set size and abstention are still computed from the held-out predictions.
An unbounded result is not a failed or skipped calibration.

This is a narrow correction, not a migration of every report field to strict
JSON: existing undefined metrics may still use NaN. It does not regenerate or
amend saved experiments, pre-registration, or measured scientific claims.
The change is independent of the FPR-threshold correction in PR #1.
