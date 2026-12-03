# PARSEC — Paraphrase-Resilient, Abstaining, Calibrated decision heads for machine-generated text

**One sentence:** detection papers report accuracy and AUROC, which hide the only
two properties that decide whether a detector is safe to deploy — whether its
probabilities mean anything, and whether it knows when to abstain. PARSEC
measures both under paraphrase attack, at a matched false-positive rate, on an
open corpus, with an open (Apache-2.0) decision head that can abstain.

## The question

How much paraphrase stress does a calibrated, abstaining decision head absorb
before **selective risk at 1% false-positive rate** collapses — and does the
abstention mechanism degrade more slowly than point accuracy?
(Full protocol: `PREREGISTRATION.md`, pre-registered 2026-10-04 before any result.)

## What was measured

- **Corpus:** 4000-row streamed slice of `liamdugan/raid` (MIT, pinned revision
  `865cac74188466cb0c3b7574a10204007b57a459`), 5 conditions × 800 rows,
  group-aware split by `source_id` (seed 1337): fit 2750 / calib 660 / eval 590.
  Details: `docs/data-card.md`; card for the slice: `docs/cards/dataset-card.md`.
- **Heads:** (B) fine-tuned `answerdotai/ModernBERT-base` binary head (3 epochs,
  seeds 42/1337/2026); (A) `jaredpalmer/kev-0.8b` zero-shot (3 wordings, no
  fitting). Card: `docs/cards/model-card.md`.
- **Estimators (exact, pre-registered):** debiased ECE (B=15) + Brier with Murphy
  decomposition + selective risk/coverage at fixed 1% (primary) and 5% FPR +
  split-conformal abstention (alpha 0.1) + temperature scaling fitted on calib
  only + bootstrap CIs on every number. Code: `src/parsec/`.
- **Headlines (temperature-scaled eval; full record `docs/RESULTS.md`):**
  mbert — ECE 0.0255/0.0681/0.0043, Brier 0.0140/0.0321/0.0009, risk@1%FPR 0.0051
  with TPR 1.0, conformal coverage 0.90–0.92; calibration degrades under
  paraphrase (ECE 0.02–0.23 vs ~0.003 clean) while risk stays ≤0.017.
  kev zero-shot — no signal (AUROC 0.40–0.49, TPR@1%FPR 0.0): a clean negative
  for zero-shot transfer, not evidence about fitted kev (not attempted).

## Why it is trustworthy

1. **Pre-registered:** question, estimators, seeds, tests, FPR points, and
   pass/fail gates were fixed in `PREREGISTRATION.md` before results existed;
   deviations (bootstrap 1000/seed-4242 vs 2000/seed-0; partition seed 1337 vs 7;
   train batch 16 vs 64 on T4 OOM) are recorded in `docs/RESULTS.md`, not hidden.
2. **Descriptive artifacts:** the committed estimators and split config are in
   `src/parsec/` and `configs/splits.yaml`. The archived `results/by_cell.json`
   records Brier decomposition checks for its 72 cells.
3. **Inferential limit:** the study report describes the clean-versus-paraphrase
   risk and true-positive-rate intervals as including zero. A legacy helper called
   `paired_diff_ci` did not preserve label/score alignment during resampling;
   [the provenance of those reported intervals remains unverified](https://github.com/M1Vj/parsec/issues/28).
   The descriptive estimates and archived outputs are unchanged; no corrected
   interval or conclusion about a difference is claimed.
4. **Scoped contribution:** exactly one compositional sentence is claimed —
   against the 37-record index in `docs/prior-art.md`, no index record combines
   ECE/Brier with abstention at matched 1% FPR under paraphrase on an open corpus
   with an open head. Two broader framings were reviewed and are explicitly
   rejected in `docs/novelty-claim.md`; they appear nowhere in this repo's prose.
5. **Negative results kept:** the kev rung's failure and the unbuilt non-native
   control slice are in the record (`docs/RESULTS.md` §6/§2), not trimmed.

## What the result does NOT show

- No accuracy/AUROC superiority over any leaderboard; no deployability proof.
- No conclusions about closed generators, non-English text, or domains other
  than English abstracts. The planned [non-native-English control](docs/cards/dataset-card.md#limitations)
  was not collected, so this study cannot assess fairness for non-native English writers.
- No transfer claim across encoders (re-fit per encoder); no watermarking,
  provenance, router, or fingerprinting claim; no fairness/demographic claim.
  (Binding list: `PREREGISTRATION.md` §6.)

## Layout

| Path | Contents |
|---|---|
| `src/parsec/` | metrics, calibration, conformal, bootstrap estimators |
| `tests/` | unit + property-style tests (must be green: gate F5) |
| `PREREGISTRATION.md` | question, estimators, seeds, tests, gates, non-claims |
| `configs/` | corpus pin, attack dose axis, splits/seeds/operating points |
| `results/` | machine-readable numbers (`summary.json`, `by_cell.json`, per-example probs) |
| `docs/RESULTS.md` | human-readable measured record + traceability |
| `docs/cards/` | model card + dataset card (publication surface) |
| `docs/paper/` | short paper draft (hypothesis, method, limits, not-claimed) |
| `docs/prior-art.md`, `docs/novelty-claim.md` | 37-record register + the compositional sentence |
| `spike/RESULTS.md` | T4 serving facts for the kev rung (4221 MiB, 295/95.5 ms) |
| `CITATION.cff` / `LICENSE` / `ENVIRONMENT.lock` | citation, Apache-2.0, historical environment notes |

## Reproduce

For local development and the offline test suite, use Python 3.10+ from the
repository root in a fresh virtual environment:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest             # gate F5: must exit 0
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`
throughout. The commands below use the same virtual environment without needing
to activate it.
The `dev` extra includes pytest and PyYAML for the checked-in config fixtures;
the core package still depends only on NumPy. Installation needs access to the
package index (or a prepared wheelhouse), but the tests do not download models
or datasets. Add the `viz` extra only if you want matplotlib rendering.

This installs compatible dependency versions, not an exact historical
environment. `ENVIRONMENT.lock` is a partial record of the original
darwin-arm64 / Python 3.14.7 run, not a pip requirements file or a complete
cross-platform lock. It does not pin all test and build dependencies.

The [legacy recomputation script](experiments/compute_metrics.py) is disabled
while [the provenance of the study’s reported intervals](https://github.com/M1Vj/parsec/issues/28)
is investigated. It used to overwrite tracked summaries. For current descriptive
reporting, use `parsec-report` into a separate output directory as shown below.

### Check prediction files before rendering

Validate a directory of per-cell prediction archives without running bootstrap
resampling or generating report artifacts:

```bash
.venv/bin/python -m parsec.cli --predictions path/to/predictions --validate-only
```

Successful validation prints a deterministic JSON inventory with contract
`parsec-validation-v1`: file and cell labels, per-cell row/class counts,
`validated_files`, `total_rows`, and `missing_cells`. Use `--quiet` for an exit-code
check. Exit 0 means the existing archive/schema and cell-key checks passed;
input errors exit 2 with details on stderr. No report output files are written.

`total_rows` sums rows across files, so repeated examples are counted repeatedly.
Missing cells come from combinations of **observed** metadata values, not an
external experiment plan. A supplied temperature is applied to logits during
validation; `calibrated` records that application, not verified fitting provenance
or calibration quality. A valid inventory does not establish scientific quality,
metric availability, input immutability, or a successful future render.

`--out`, `--results-md`, `--bootstrap-resamples`, and `--fresh-output` are rendering options and
cannot be combined with `--validate-only`. Rendering remains unchanged:

```bash
.venv/bin/python -m parsec.cli --predictions path/to/predictions --out report-output
```

To refuse an existing destination, use `--fresh-output` with a new directory
whose parent already exists:

```bash
.venv/bin/python -m parsec.cli --predictions path/to/predictions --out report-new --fresh-output
```

In this mode, any optional `--results-md` must be a direct child of `--out`
(for example, `report-new/RESULTS.md`). Use the same case-preserving directory path as
`--out`; `./` and equivalent absolute paths are fine, but alternate casing,
symlink aliases, and different parent traversal are not. Without `--fresh-output`, deliberate
rerenders to existing separate files still work. A failed render can leave
partial output in its new directory; inspect it and choose another path to retry.

In a rendered `summary.json`, `versions.git_sha` identifies the checkout HEAD
when PARSEC runs from its tracked source tree. It does not certify that the
working tree was clean. A normal package install reports `unknown`. For a
reproducible run from a locally built package, record the source commit and
package checksum separately.

For Python callers, `parsec.report.validate_predictions(path)` returns the same
inventory without printing. It reads the same arrays as rendering, so validation
is not a constant-memory archive scanner.

Compute reference (per campaign runbook): Colab Tesla T4 at 1.19 units/hour;
reported lane spend ~1.9 h wall ≈ 2.3 units (units derived from measured wall).
Recommended entry order for a stranger: this README → `PREREGISTRATION.md` §1–§2
→ `docs/RESULTS.md` → `docs/paper/paper.md`.

<!-- PLACEHOLDER-RESULTS-REFRESH
     If the results lane regenerates results/, update only the "Headlines" numbers
     to the new summary.json values (prose unchanged) and re-stamp the source line.
     This placeholder is not a result. -->
