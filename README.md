# PARSEC — Paraphrase-Resilient, Abstaining, Calibrated Decision Heads for Machine-Generated Text

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Core: Pure NumPy](https://img.shields.io/badge/core-pure--NumPy-013243.svg)](pyproject.toml)
[![Protocol: Recorded](https://img.shields.io/badge/protocol-recorded-2ea44f.svg)](docs/phase2/PREREGISTRATION_P2.md)
[![Citation: CFF](https://img.shields.io/badge/citation-CITATION.cff-orange.svg)](CITATION.cff)

**[Read the Phase 2 paper](docs/phase2/paper_v2.md)** · [Results](docs/phase2/RESULTS_P2.md) · [Archive audit](docs/phase2/ARCHIVE_AUDIT.md) · [Phase 1 paper](docs/paper/paper.md)

Can an AI-text detector calibrated to flag 1% of human writing maintain that rate on student essays? In the primary ModernBERT-large run, it flagged over 94% of human essays in both the worst-affected English-learner group and the native-writing reference group. The paper examines why aggregate calibration scores can hide this failure.

---

## AI Involvement & Transparency Disclosure

This research program and repository involved **heavy AI assistance across the full
research lifecycle**. AI coding and research agents were used extensively for
ideation and literature synthesis, experimental protocol design, pure-NumPy
library and test implementation, remote GPU experiment orchestration, statistical
verification, figure and table generation, adversarial self-auditing, and
manuscript/documentation drafting and editing. All work was executed under the
human author's direction, oversight, verification, and release approval. Every
empirical metric is generated programmatically from archived artifacts with
SHA-256 provenance and automated cross-checks rather than hand-transcribed.

---

## Program Overview: Phase 1 (Frozen Baseline) & Phase 2 (`PARSEC-v2`)

PARSEC is organized into two cleanly separated research phases. **Every frozen
Phase 1 artifact (`PREREGISTRATION.md`, `docs/RESULTS.md`, `docs/prior-art.md`,
`docs/novelty-claim.md`, `docs/conformal-boundaries.md`, `docs/data-card.md`,
`docs/cards/*`, `docs/paper/paper.md`, `results/` v1, and all Phase 1 tests) is
strictly preserved without mutation.**

| Dimension | Phase 1 (Frozen Baseline — `2026-10-04`) | Phase 2 (`PARSEC-v2` — Recorded Protocol `2026-12-04`) |
| --- | --- | --- |
| **Protocol & Spec** | [`PREREGISTRATION.md`](PREREGISTRATION.md) | [`docs/phase2/PREREGISTRATION_P2.md`](docs/phase2/PREREGISTRATION_P2.md) · [`configs/phase2/phase2_spec.yaml`](configs/phase2/phase2_spec.yaml) |
| **Data Spine** | 4,000-row RAID slice (`5 × 800`, `source_id` seed 1337: fit 2750 / calib 660 / eval 590) | Full `source_id`-disjoint RAID spine (`~13,371` unique clean humans: 37.5% `fit` / 15.0% `calib_fit` / 22.5% `calib_conf` / 25.0% `eval`, seed `20261204`) + BEA-2019 `W&I+LOCNESS` + `ELLIPSE` + `PERSUADE 2.0` + `MAGE` |
| **Backbones & Refs** | `ModernBERT-base` (3 seeds) + `kev-0.8b` zero-shot negative control | `ModernBERT-large` (395M), `DeBERTa-v3-large` (435M), authentic LoRA-fitted `kev-0.8b` (`PointerHead` on `Qwen3.5-0.8B-Base`), `Qwen2.5-1.5B` surprisal (`DivEye`), `RADAR-Vicuna-7B`, and contamination-guarded `desklib-v1.01` |
| **Paraphrase Stress** | RAID single-attack paraphrase cell | Bidirectional full-document recursive trajectories ($k = 0 \dots 4$): `Qwen2.5-7B-Instruct` calibration vs. unseen `OLMo-2-1124-7B-Instruct` and `Mistral-7B-Instruct-v0.3` evaluation |
| **Calibration & Abstention** | Global temperature scaling + split-conformal ($\alpha = 0.10$) | Pure-NumPy **D-QATS** + Unified Style-Stratified Mondrian & 5-fold Cross-Fitted Weighted Conformal (**`SS-WCP`**) with P0-1 `min_human_stratum_size >= 250` guard, exact Tibshirani $+\infty$ unbounded guard, empirical weight-deviation diagnostic (inspired by Barber et al., 2023), and early-kill gated H4 velocity |
| **Statistical Control** | Percentile bootstrap CIs + Gates `F1`–`F5` | `source_id`-clustered paired bootstrap (`n=2000`, `seed=0`) + Holm-Bonferroni FWER ($\alpha_{\text{FWER}} = 0.05$) across Gates `P2-F1`–`P2-F7` |
| **Prior-Art Scope** | 37-record index ([`docs/prior-art.md`](docs/prior-art.md)) | Late-2026 positioning addendum ([`docs/phase2/prior-art-addendum.md`](docs/phase2/prior-art-addendum.md)) covering `arXiv:2611.10901`, `arXiv:2610.00883`, `arXiv:2610.34329`, `arXiv:2606.14060`, `arXiv:2505.05084`, `arXiv:2608.26710` |
| **Results & Manuscript** | [`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/paper/paper.md`](docs/paper/paper.md) | [`docs/phase2/RESULTS_P2.md`](docs/phase2/RESULTS_P2.md) · [`docs/phase2/paper_v2.md`](docs/phase2/paper_v2.md) (rendered from `results/phase2/summary_p2.json` via [`render_paper_p2.py`](experiments/phase2/render_paper_p2.py) and audited by [`verify_paper_numbers.py`](experiments/phase2/verify_paper_numbers.py)) |

---

## Phase 2 (`PARSEC-v2`) Empirical Headline Findings

Full machine-verified results live in [`docs/phase2/RESULTS_P2.md`](docs/phase2/RESULTS_P2.md) and [`docs/phase2/paper_v2.md`](docs/phase2/paper_v2.md) (`results/phase2/summary_p2.json`, `19` evaluated runs across `93,062` rows plus `8,000` H4 velocity documents; `18` RAID-OOD-eligible after barring RAID-trained `ext_desklib`). **Protocol timing & primary-run note:** `PREREGISTRATION_P2.md` and `phase2_spec.yaml` record `2026-12-04`, but this repository imported the protocol files and Phase 2 outputs together in commit `06cf1fa`, so pre-execution timing is recorded rather than independently proven. Single-run gate verdicts (`P2-F1`–`P2-F5`) evaluate `clean_fit` seed `42` as a code default (`_select_primary_run`), not fixed as the sole gate seed in `PREREGISTRATION_P2.md`; within `P2-F1`, `clean_best_ece_db` takes the minimum across all 18 eligible non-barred models (`0.0035`, `mbert_large_para_aug_s1337`), whereas the remaining `P2-F1` metrics and p-value evaluate primary seed `42` (`mbert_large_clean_fit_s42`, clean ID `ECE_db=0.0040`).

- **Recorded-Protocol Falsification Scorecard (`P2-F1`–`P2-F7`):** `1` pass (`P2-F1` scale replication), `4` kill (`P2-F2` `kev_fitted` seed-42 boundary, `P2-F3` D-QATS, `P2-F4` `SS-MCP` pipeline kill under `K = 1` fallback, `P2-F6` H4 temperature booster), and `2` fail (`P2-F5` shift coverage under 100% unseen-paraphraser streams and `P2-F7` tracked storage size). Holm-Bonferroni FWER ($\alpha_{\text{FWER}} = 0.05$) in `gate_family` adjusts only 5 single-metric two-sided tests (`P2-F1` DIPPER vs. clean `ECE_db`, `P2-F3` D-QATS vs. Global T-scaling OOD `ECE_db`, `P2-F4` `SS-MCP` vs. `global_split` pooled ESL FPR [no paired test vs. Length-MCP archived], `P2-F5` 100%-stream `SS-WCP` vs. Mahalanobis AURC, `P2-F6` H4 `vel` vs. `base` paraphrase `ECE_db`, where `p_holm=0.0050` reflects a small *worsening* from `0.2305` to `0.2374`); the 114-test pooled diagnostic family hits the `n=2000` Monte Carlo floor (`0/114` reject by construction). On `P2-F7`, the archived record marks the pure-NumPy core AST check, frozen Phase 1 preservation, and a retrospectively added `pytest` receipt (`0bbd5da`, without an archived test log — distinct from running `pytest` on the current checkout; fresh CLI W7 reruns mark `pytest` unverified) as passing; the gate fails on tracked `results/phase2/` storage (`329.65 MB` across `50` files, including `320.3 MB` for the 23 `.npz` prediction archives, vs. the recorded `50 MB` limit).
- **Scale Replication & Dual Unicode Audit (`P2-F1`: `pass`, `p_holm=0.0050`):** `P2-F1`'s clean-calibration threshold checks `clean_best_ece_db=0.0035` (minimum across all 18 eligible non-barred models, attained by `mbert_large_para_aug_s1337`), while its other metrics and p-value evaluate code-default primary `ModernBERT-large` (`mbert_large_clean_fit_s42`), where clean ID (`eval_clean_id`, ID generators only) `ECE_db` is `0.0040` (`TPR@1%FPR=0.9892`, `risk@1%FPR=0.0098`) versus `0.2553` under unseen DIPPER paraphrase (`eval_dipper_paraphrase`, mixed ID + OOD generators, combining paraphrase and generator shift; `risk@1%FPR=0.3082`, `TPR@1%FPR=0.6609`; `P2-F1` p-value tests this `ECE_db` difference). Inference-only NFKC normalization raises `zero_width_space` `TPR@1%FPR` from `0.3200` to `0.9957` (`ECE_db` `0.2734` to `0.0095`) while leaving `homoglyph` attacks near raw levels (`0.7529` to `0.7543`).
- **Authentic LoRA-Fitted `kev_fitted` (`P2-F2`: `kill` on code-default seed 42):** Overturns Phase 1's zero-shot failure (`AUROC` 0.40–0.49) to `AUROC=0.9958` and clean OOD `TPR@1%FPR=0.9673` (within `0.0225` of `ModernBERT-large`), with 3-seed `clean_fit` `ECE_db` `0.0264 ± 0.0244` (`s1337=0.0045`, `s2026=0.0220` both clear `<= 0.05`; code-default `s42=0.0527` narrowly crosses the `0.05` recorded threshold). W3/W4 training scripts apply hardware-adaptive `max_length`, batch/accumulation, and wall-clock training guards (and W4 loads `jaredpalmer/kev-0.8b` via `strict=False` warm-start inside a `try/except`); archived `metadata_json` confirms W3 `max_length` (`1024` for `mbert_large_clean_fit_s2026`, `512` for the other five `ModernBERT-large` and four `DeBERTa-v3-large` runs) but omits batch/step completion, W4 `max_length`, and warm-start matched-key status, so any truncation or partial warm-start load is unrecorded rather than established.
- **Essay-Domain Overflagging vs. ESL-Specific Harm & Conformal Tradeoff (`P2-F4`: `kill` [pipeline kill], `P2-F5`: `fail`):** On `mbert_large_clean_fit_s42`, `SS-MCP` (`K = 1`, identical to `global_split`) yields worst-group ESL FPR `0.9477` (`ellipse_ell`) alongside composite negative-control FPR `0.7847` and signed reference gap `-0.0178` (`ellipse_ell` `0.9477` minus native `persuade_native` `0.9655`, while in-domain RAID `abstracts`/`poetry` stays `0.0087`). Across 3 `clean_fit` seeds, `ModernBERT-large` shows worst-group ESL FPR `0.9467 ± 0.0020` with negative-control FPR `0.7827 ± 0.0018`, and `kev_fitted` shows `0.9424 ± 0.0096` with negative-control FPR `0.7639 ± 0.0259` (`para_aug` leaves worst-group ESL FPR at `0.8614 ± 0.1061` and `0.7207 ± 0.2972`). Because native US student essays (`persuade_native`) are flagged at rates matching or exceeding ESL essays, those RAID-trained runs demonstrate severe **essay-domain overflagging** rather than evidence of ESL-specific harm exceeding native student writers (positive signed ESL-minus-native gaps appear on models that do not collapse on `persuade_native`: `ext_radar` `+0.5189`, `ext_desklib` `+0.2762`, `deberta_large_clean_fit_s42` `+0.0522`, and `zs_surprisal` `+0.0656`). Stage W7 enforced `min_human_stratum_size >= 250` on `calib_fit` (`2,028` clean humans) rather than the registered `calib_conf` (`2,952` clean humans), collapsing `SS-MCP` to `K = 1` across all 19 runs so every run matches `global_split` worst-group ESL FPR; `P2-F4` is therefore a **pipeline kill** and the multistratum effect of active style stratification is **not evaluable** (not evidence against active style stratification). Stage W7's `length_mcp_2505_05084` ablation also runs as a length-binned, abstaining `SSWCP` proxy (`use_length_mcp=True`) rather than standalone forced-binary `LengthBinnedMCP`, showing small-bin unbounded quantiles and elevated abstention alongside its lower observed ESL/negative-control FPR (no causal explanation claimed). All five conformal variants also share D-QATS probabilities `p_for_h3`, limiting causal attribution. Density-ratio weighting with target rows reused in four of five fitting folds (`SS-WCP`, identical to `PS-WCP` under `K = 1`) cuts `mbert_large_clean_fit_s42` worst-group ESL FPR from `0.9477` to `0.0571` and native negative-control FPR from `0.7847` to `0.0095` via Tibshirani unbounded-quantile abstention (`0.8878` unbounded fraction, `0.8783` ESL / `0.7813` native abstention), but this seed-42 drop does not replicate on `s1337` (`0.9418`) or `s2026` (`0.9423`, both `0.0000` unbounded fraction). On the 100%-shifted stream, Global Split, SS-MCP, PS-WCP and SS-WCP all score `0.1901` AURC. Each improves by `18.6%` over Mahalanobis (`0.2337`), with zero incremental gain from SS-WCP over Global Split. In both H3b and `defense_pareto`, conformal and Mahalanobis AURC score `p_dqats` at Global T-scaling's `tau_cal` rather than D-QATS's own threshold, comparing selective-confidence ranking only under that fixed archived rule. The adjusted `p_holm=0.0050` compares SS-WCP to Mahalanobis only. Coverage misses the `[0.87, 0.95]` band, and the archived `tv_bound` metric is an empirical weight-deviation diagnostic rather than a formal Barber et al. coverage bound.
- **Multi-Dose Survival & Manifold Contraction Velocity (`P2-F3`: `kill`, `P2-F6`: `kill`):** Across unseen `OLMo-2-7B` and `Mistral-7B-v0.3` recursive trajectories ($k = 0 \dots 4$), D-QATS shows a `21.1%` lower `ECE_db` than Global T-scaling (`0.2657` to `0.2097`, `p_holm=0.0050` on OOD `ECE_db`), but Global T-scaling fits on clean `calib_fit` only whereas D-QATS and the other recalibrators fit on `calib_fit` plus `calib_traj`, so that reduction is not attributable solely to dose conditioning. On the same `calib_fit` plus `calib_traj` split, D-QATS (`0.2097`) improves `2.2%` over Static QATS (`0.2145`), lags shift-blind Platt (`0.1303`), spline (`0.1250`), isotonic (`0.1268`), and Dirichlet (`0.1408`) recalibration, and incurs clean drift (`0.0799`). Pillar 4 (`H4`) clears its `0.60` Burst-1 pilot threshold (`AUROC=0.9281`), but while `calib_vel` is `source_id`-disjoint from `eval_vel`, the 1,000-doc pilot contrasts ESL human essays against a RAID AI pool (clean and paraphrase rows) sampled from `eval_vel` — confounding domain with class and overlapping the `eval_vel` evaluation split; Stage W7 fits velocity D-QATS with `dose_targets=None` (unsupervised standardized RMS of `[v, s2, dppl]`) and calibrates `tau_base`/`tau_vel` in-sample on `calib_vel`, failing as a sign-preserving temperature booster on `eval_vel` (`ESL FPR` `0.7953` to `0.8013`; single-pass RAID paraphrase `ECE_db` worsens from `0.2305` to `0.2374`, two-sided `p_holm=0.0050`).
- **Publication Figures (Okabe-Ito 300-DPI PNG + SVG):** [`fig1_esl_fpr_disparity.png`](results/phase2/figures/fig1_esl_fpr_disparity.png) · [`fig2_recursive_survival.png`](results/phase2/figures/fig2_recursive_survival.png) · [`fig3_defense_pareto.png`](results/phase2/figures/fig3_defense_pareto.png) · [`fig4_kev_and_h4_diagnostics.png`](results/phase2/figures/fig4_kev_and_h4_diagnostics.png).

---

## Phase 2 (`PARSEC-v2`) Four-Pillar Architecture

```text
  [RAID ~13,371 unique source_ids + BEA-2019 W&I+LOCNESS + ELLIPSE + PERSUADE 2.0 + MAGE]
         |
         |  Deterministic source_id hash (seed 20261204) — Zero cross-split leakage
         |  Raw-train / Dual-eval Unicode Policy (arXiv:2610.00883 guard)
         v
  +--------------------------------------------------------------------------------+
  | Pillar 1 (H1): Scale Backbones & Authentic PointerHead kev_fitted              |
  |   ModernBERT-large (395M) | DeBERTa-v3-large (435M) | LoRA kev-0.8b            |
  |   Outputs: raw pre-temperature logits z(x), PCA-32 style/shift features        |
  +--------------------------------------------------------------------------------+
         |
         v
  +--------------------------------------------------------------------------------+
  | Pillar 2 (H2): Bidirectional Multi-Dose Survival (k=0..4) & D-QATS             |
  |   calib_traj (Qwen2.5-7B) -> eval_traj (unseen OLMo-2-7B + Mistral-7B-v0.3)    |
  |   Pure-NumPy ridge dose regressor d_hat(x) + quantile-adaptive log-temp        |
  +--------------------------------------------------------------------------------+
         |
         v
  +--------------------------------------------------------------------------------+
  | Pillar 3 (H3): Unified SS-WCP Conformal Abstention (calib_fit -> calib_conf)   |
  |   H3a SS-MCP: K in {4,6} style Mondrian (min_human >= 250, alpha=0.01)         |
  |   H3b PS-WCP: 5-fold Newton-IRLS w_hat(x) (w_max=10, Tibshirani +inf guard)    |
  |   5 nominal variants incl. length-binned SSWCP proxy (2505.05084) & Mahal OOD  |
  +--------------------------------------------------------------------------------+
         |
         v
  +--------------------------------------------------------------------------------+
  | Pillar 4 (H4): Early-Kill Gated Manifold Contraction Velocity (Qwen3-4B, M=4)  |
  |   Burst-1 locked 1,000-doc pilot (abort Bursts 2-5 if AUROC < 0.60)            |
  +--------------------------------------------------------------------------------+
         |
         v
  [Stage W7 Offline Pure-NumPy Analysis -> summary_p2.json -> render_paper_p2.py -> verify_paper_numbers.py]
```

All core statistical estimators under `src/parsec/` (`metrics.py`, `bootstrap.py`,
`calibration.py`, `calibrators.py`, `dqats.py`, `conformal.py`,
`shift_conformal.py`, `ss_wcp.py`, `report_p2.py`) remain **pure NumPy + Python
stdlib** (enforced by AST tests in
[`tests/phase2/test_p1_preservation_and_numpy_only.py`](tests/phase2/test_p1_preservation_and_numpy_only.py)).

---

## Phase 1 Frozen Benchmark Summary (Preserved Verbatim)

### The question

How much paraphrase stress does a calibrated, abstaining decision head absorb
before **selective risk at 1% false-positive rate** collapses — and does the
abstention mechanism degrade more slowly than point accuracy?
(Full protocol: [`PREREGISTRATION.md`](PREREGISTRATION.md), pre-registered 2026-10-04 before any result.)

### What was measured

- **Corpus:** 4000-row streamed slice of `liamdugan/raid` (MIT, pinned revision
  `865cac74188466cb0c3b7574a10204007b57a459`), 5 conditions × 800 rows,
  group-aware split by `source_id` (seed 1337): fit 2750 / calib 660 / eval 590.
  Details: [`docs/data-card.md`](docs/data-card.md); card for the slice: [`docs/cards/dataset-card.md`](docs/cards/dataset-card.md).
- **Heads:** (B) fine-tuned `answerdotai/ModernBERT-base` binary head (3 epochs,
  seeds 42/1337/2026); (A) `jaredpalmer/kev-0.8b` zero-shot (3 wordings, no
  fitting). Card: [`docs/cards/model-card.md`](docs/cards/model-card.md).
- **Estimators (exact, pre-registered):** debiased ECE (B=15) + Brier with Murphy
  decomposition + selective risk/coverage at fixed 1% (primary) and 5% FPR +
  split-conformal abstention (alpha 0.1) + temperature scaling fitted on calib
  only + bootstrap CIs on every number. Code: `src/parsec/`.
- **Headlines (temperature-scaled eval; full record [`docs/RESULTS.md`](docs/RESULTS.md)):**
  mbert — ECE 0.0255/0.0681/0.0043, Brier 0.0140/0.0321/0.0009, risk@1%FPR 0.0051
  with TPR 1.0, conformal coverage 0.90–0.92; calibration degrades under
  paraphrase (ECE 0.02–0.23 vs ~0.003 clean) while risk stays ≤0.017.
  kev zero-shot — no signal (AUROC 0.40–0.49, TPR@1%FPR 0.0): a clean negative
  for zero-shot transfer, not evidence about fitted kev (not attempted in Phase 1).

### Why it is trustworthy

1. **Pre-registered:** question, estimators, seeds, tests, FPR points, and
   pass/fail gates were fixed in [`PREREGISTRATION.md`](PREREGISTRATION.md) before results existed;
   deviations (bootstrap 1000/seed-4242 vs 2000/seed-0; partition seed 1337 vs 7;
   train batch 16 vs 64 on T4 OOM) are recorded in [`docs/RESULTS.md`](docs/RESULTS.md), not hidden.
2. **Descriptive artifacts:** the committed estimators and split config are in
   `src/parsec/` and `configs/splits.yaml`. The archived `results/by_cell.json`
   records Brier decomposition checks for its 72 cells.
3. **Inferential limit:** the Phase 1 study report describes the clean-versus-paraphrase
   risk and true-positive-rate intervals as including zero. A legacy helper called
   `paired_diff_ci` did not preserve label/score alignment during resampling;
   [the provenance of those reported intervals remains unverified](https://github.com/M1Vj/parsec/issues/28).
   The descriptive estimates and archived outputs are unchanged; no corrected
   interval or conclusion about a difference is claimed for Phase 1. Phase 2
   uses `source_id`-clustered paired bootstrap (`parsec.bootstrap.paired_bootstrap_diff_ci`)
   with aligned cluster resampling.
4. **Scoped contribution:** in Phase 1, exactly one compositional sentence is claimed —
   against the 37-record index in [`docs/prior-art.md`](docs/prior-art.md), no index record combines
   ECE/Brier with abstention at matched 1% FPR under paraphrase on an open corpus
   with an open head. Two broader framings were reviewed and are explicitly
   rejected in [`docs/novelty-claim.md`](docs/novelty-claim.md); they appear nowhere in this repo's prose.
   Phase 2 extends this positioning against 2025–late-2026 literature in
   [`docs/phase2/prior-art-addendum.md`](docs/phase2/prior-art-addendum.md).
5. **Negative results kept:** the Phase 1 kev zero-shot rung's failure and the unbuilt non-native
   control slice are in the record ([`docs/RESULTS.md`](docs/RESULTS.md) §6/§2), not trimmed; Phase 2
   explicitly operationalizes open ESL fairness and early-kill negative gates.

### What the Phase 1 result does NOT show

- No accuracy/AUROC superiority over any leaderboard; no deployability proof.
- No conclusions about closed generators, non-English text, or domains other
  than English abstracts. The planned [non-native-English control](docs/cards/dataset-card.md#limitations)
  was not collected in Phase 1, so Phase 1 cannot assess fairness for non-native English writers
  (addressed openly in Phase 2 via BEA-2019 `W&I+LOCNESS`, `ELLIPSE`, and `PERSUADE 2.0`).
- No transfer claim across encoders (re-fit per encoder); no watermarking,
  provenance, router, or fingerprinting claim; no fairness/demographic claim in Phase 1.
  (Binding list: [`PREREGISTRATION.md`](PREREGISTRATION.md) §6; Phase 2 non-claims:
  [`docs/phase2/prior-art-addendum.md`](docs/phase2/prior-art-addendum.md) §2.)

---

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/parsec/` | Pure-NumPy metrics, calibration, D-QATS, conformal, `SS-WCP`, cluster bootstrap, and `parsec-report` / `parsec-report-v2` CLIs |
| `tests/` | Phase 1 unit + property tests (gate `F5`) and `tests/phase2/` offline Phase 2 & preservation tests (gate `P2-F7`) |
| [`PREREGISTRATION.md`](PREREGISTRATION.md) | Frozen Phase 1 question, estimators, seeds, tests, gates, non-claims |
| [`docs/phase2/PREREGISTRATION_P2.md`](docs/phase2/PREREGISTRATION_P2.md) | Recorded Phase 2 four-pillar protocol (dated `2026-12-04`; imported with outputs in `06cf1fa`), P0-1 human budget, Unicode policy, and Gates `P2-F1`–`P2-F7` |
| [`docs/phase2/prior-art-addendum.md`](docs/phase2/prior-art-addendum.md) | Late-2026 prior-art boundary (`arXiv:2611.10901`, `arXiv:2610.00883`, `arXiv:2610.34329`, `arXiv:2606.14060`, `arXiv:2505.05084`, `arXiv:2608.26710`) |
| `docs/phase2/templates/` | Deterministic templates ([`RESULTS_P2.tmpl.md`](docs/phase2/templates/RESULTS_P2.tmpl.md), [`paper_v2.tmpl.md`](docs/phase2/templates/paper_v2.tmpl.md)) populated strictly from `results/phase2/summary_p2.json` |
| `configs/` & [`configs/phase2/phase2_spec.yaml`](configs/phase2/phase2_spec.yaml) | Frozen Phase 1 pins + canonical Phase 2 experimental specification |
| `experiments/phase2/` | Phase 2 stages (`w0`–`w7`), [`render_paper_p2.py`](experiments/phase2/render_paper_p2.py), and [`verify_paper_numbers.py`](experiments/phase2/verify_paper_numbers.py) |
| `results/` & `results/phase2/` | Phase 1 machine-readable summaries (`summary.json`, `by_cell.json`) and Phase 2 SHA-256 manifests (`manifest_p2_data.json`, `summary_p2.json`, tables, figures) |
| [`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/paper/paper.md`](docs/paper/paper.md) | Frozen Phase 1 measured record and short paper draft |
| `docs/cards/` · [`docs/data-card.md`](docs/data-card.md) | Model card, dataset card, and corpus documentation |
| [`docs/prior-art.md`](docs/prior-art.md) · [`docs/novelty-claim.md`](docs/novelty-claim.md) · [`docs/conformal-boundaries.md`](docs/conformal-boundaries.md) | 37-record Phase 1 register, compositional novelty sentence, and conformal boundary notes |
| [`spike/RESULTS.md`](spike/RESULTS.md) | T4 serving facts for the kev rung (4221 MiB, 295/95.5 ms) |
| [`CITATION.cff`](CITATION.cff) · [`LICENSE`](LICENSE) · [`ENVIRONMENT.lock`](ENVIRONMENT.lock) | Citation metadata, Apache-2.0 license, and historical environment notes |

---

## Reproducible Quickstart

### 1. Offline development and full test suite

Use a full Git clone and Python 3.10+. The rendered paper and summary are directly
readable. For the tests and archive audit, restore the 23 prediction files from
commit `7b6f02e` with the command below. It checks each SHA-256 digest before
installing missing files and refuses to overwrite local changes. Allow 321 MB of
free space. A source ZIP or shallow clone alone lacks the archived blobs.

```bash
python3 experiments/phase2/restore_predictions.py
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest             # Gate F5 + P2-F7 test/pure-NumPy sub-checks: must exit 0
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`
throughout. The commands below use the same virtual environment without needing
to activate it.
The `dev` extra includes `pytest` and `PyYAML` for the checked-in config fixtures;
the core package still depends only on `numpy>=1.24`. Installation needs access to the
package index (or a prepared wheelhouse), but the tests do not download models
or datasets. Add the `viz` extra (`pip install -e ".[dev,viz]"`) only if you want
`matplotlib` figure rendering.

This installs compatible dependency versions, not an exact historical
environment. [`ENVIRONMENT.lock`](ENVIRONMENT.lock) is a partial record of the original
darwin-arm64 / Python 3.14.7 run, not a pip requirements file or a complete
cross-platform lock. It does not pin all test and build dependencies.

### 2. Phase 2 Offline Analysis, Deterministic Manuscript Render & Strict Verification

Use the [archive audit](docs/phase2/ARCHIVE_AUDIT.md) to check the saved comparisons,
summary digest and prediction metadata. The following commands reproduce the papers
from the archived summary without rerunning the analysis.

```bash
# 1. Inspect the recorded results and metadata without loading prediction arrays
.venv/bin/python experiments/phase2/audit_archive_p2.py --format text --strict

# 2. Deterministically populate docs/phase2/RESULTS_P2.md and docs/phase2/paper_v2.md
.venv/bin/python experiments/phase2/render_paper_p2.py \
  --summary results/phase2/summary_p2.json \
  --out-dir docs/phase2

# 3. Check reported values, gate labels, Markdown, privacy patterns and links offline
.venv/bin/python experiments/phase2/verify_paper_numbers.py \
  --summary results/phase2/summary_p2.json \
  --docs docs/phase2/RESULTS_P2.md docs/phase2/paper_v2.md README.md
```

For a new W7 analysis, use a separate output directory. The current pipeline
computes the paired Length-MCP contrast absent from the archive, measures live
storage, and treats pytest as unverified when invoked from the command line.
The archived P2-F4 test used Global Split. The archived P2-F7 storage check
failed, and its archived `pytest` receipt was added retrospectively in `0bbd5da`
without an archived test log; run `pytest` directly to verify the current
checkout.

```bash
rerun_dir="$(mktemp -d)" || exit 1
.venv/bin/python experiments/phase2/w7_run_analysis.py \
  --pred-dir results/phase2/predictions --out-dir "$rerun_dir"
```

The standalone pure-NumPy Phase 2 reporting CLI is also installed as an entry point:

```bash
.venv/bin/parsec-report-v2 --predictions path/to/p2_preds --out path/to/p2_out
```

### 3. Phase 1 Prediction Validation & Reporting CLI

The [legacy recomputation script](experiments/compute_metrics.py) is disabled
while [the provenance of the study's reported intervals](https://github.com/M1Vj/parsec/issues/28)
is investigated. It used to overwrite tracked summaries. For current descriptive
reporting, use `parsec-report` into a separate output directory as shown below.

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

---

## Compute Reference & Recommended Reading Order

- **Phase 1 compute reference** (per campaign runbook): Colab Tesla T4 at 1.19 units/hour;
  reported lane spend ~1.9 h wall ≈ 2.3 units (units derived from measured wall).
- **Phase 2 compute budget & observed execution** (recorded in [`configs/phase2/phase2_spec.yaml`](configs/phase2/phase2_spec.yaml)):
  At the archived checkpoint, tracked files under `results/phase2/` totaled `329.65 MB` across `50` files (the `23` prediction archives alone occupy `320.3 MB`), exceeding the recorded `50 MB` limit, so engineering gate `P2-F7` fails on storage size while its pure-NumPy core, frozen Phase 1 preservation, and retrospectively recorded `pytest` receipt (added in `0bbd5da` without an archived test log; distinct from running `pytest` on the current checkout) are marked passing. The current tree tracks 9,320,482 bytes in that directory. This packaging change preserves both the original Git objects and the failed historical verdict. See [the Phase 2 limitations](docs/phase2/paper_v2.md) for the recorded deviations.
- **Recommended entry order:**
  - Phase 1 (frozen): this README → [`PREREGISTRATION.md`](PREREGISTRATION.md) §1–§2 → [`docs/RESULTS.md`](docs/RESULTS.md) → [`docs/paper/paper.md`](docs/paper/paper.md).
  - Phase 2 (`PARSEC-v2`): this README → [`docs/phase2/PREREGISTRATION_P2.md`](docs/phase2/PREREGISTRATION_P2.md) → [`docs/phase2/prior-art-addendum.md`](docs/phase2/prior-art-addendum.md) → [`docs/phase2/RESULTS_P2.md`](docs/phase2/RESULTS_P2.md) → [`docs/phase2/paper_v2.md`](docs/phase2/paper_v2.md).

## Citation & License

Licensed under the [Apache License 2.0](LICENSE). If you use PARSEC or PARSEC-v2
in your research, please cite via [`CITATION.cff`](CITATION.cff).
