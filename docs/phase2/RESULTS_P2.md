# PARSEC Phase 2 (v2) — Measured Experimental Results Record

> **Deterministic Artifact Guarantee:** Every empirical metric, gate verdict, confidence summary, and table in this document is rendered directly from [`summary_p2.json`](../../results/phase2/summary_p2.json) via `experiments/phase2/render_paper_p2.py` and verified by `experiments/phase2/verify_paper_numbers.py`. Zero numbers are hand-transcribed.

## AI Involvement & Transparency Disclosure

AI coding and research agents were heavily involved across ideation/literature review, experimental design and software implementation, remote GPU experiment orchestration, statistical verification, figure and table generation, adversarial auditing, and drafting/editing of this results record, operating under the human author's direction, oversight, and release approval. All numbers remain machine-bound to SHA-256-verified experimental archives.

## 0. Provenance & Run Configuration

| Field | Value |
| --- | --- |
| Report Contract | `parsec-phase2-w7-v2` |
| Summary File | [`summary_p2.json`](../../results/phase2/summary_p2.json) |
| Summary SHA-256 | `6f9c5d64c3073aae904ff2448f0042c8ee31154df2536698822296e3f38bf68d` |
| Evaluated Backbone Runs (`total` / `RAID-OOD-eligible`) | `19` / `18` |
| RAID-OOD Barred Runs (Contamination Guard) | `ext_desklib` |
| Canonical Primary `ModernBERT-large` Run (code default `clean_fit` seed 42) | `mbert_large_clean_fit_s42` |
| Canonical Primary `kev_fitted` Run (code default `clean_fit` seed 42) | `kev_fitted_clean_fit_s42` |
| Cluster Bootstrap Resamples / Seed | `2000` / `0` |
| Holm-Bonferroni FWER $\alpha_{\text{FWER}}$ | `0.05` |
| Style Mondrian $K$ Candidates / Min Human Stratum Size (registered `calib_conf`; W7 enforced `calib_fit`) | `[4, 6]` / `250` |
| Recorded Protocol (dated `2026-12-04`; imported with outputs in `06cf1fa`, timing recorded rather than independently proven) | [`PREREGISTRATION_P2.md`](PREREGISTRATION_P2.md) |
| Canonical Config | [`phase2_spec.yaml`](../../configs/phase2/phase2_spec.yaml) |
| Phase 1 Frozen Results (Unmodified) | [`docs/RESULTS.md`](../RESULTS.md) |

---

## 1. Recorded-Protocol Falsification Gate Scorecard (`P2-F1`–`P2-F7`)

- **Protocol Timing & Primary-Run Scope:** `PREREGISTRATION_P2.md` and `phase2_spec.yaml` record `2026-12-04`, but the repository imported protocol files and Phase 2 outputs together in commit `06cf1fa`; pre-execution timing is therefore recorded rather than independently proven. Single-run gates (`P2-F1`–`P2-F5`) evaluate `clean_fit` seed `42` (`mbert_large_clean_fit_s42`, `kev_fitted_clean_fit_s42`) as a code default (`_select_primary_run`), not fixed as the sole gate seed in `PREREGISTRATION_P2.md`; within `P2-F1`, `clean_best_ece_db` (`0.0035`) uses the minimum across eligible non-barred models while its remaining metrics and p-value use primary seed `42`.
- **Gate Tally:** `1` passed, `4` killed, `2` failed, `0` pending (`not_yet_run`).
- **Holm-Bonferroni FWER ($\alpha_{\text{FWER}} = 0.05$) & Multiple-Testing Scope:** `4` of `5` primary gate-family two-sided tests reject (`p_holm` in the gate table below; covers only those five single-metric tests, not every sub-criterion or seed, and includes an adverse-direction rejection on `P2-F6`). In the pooled per-run diagnostic family (`114` tests), `0` reject automatically because `n_resamples=2000` imposes a minimum two-sided Monte Carlo floor of `0.0010` (step-down product `0.1139 > 0.05`).

| Gate  | Hypothesis                                    | Status | Reason                                                | p_raw  | p_holm |
| ----- | --------------------------------------------- | ------ | ----------------------------------------------------- | ------ | ------ |
| P2-F1 | H1a (Scale Replication)                       | pass   | clean_calibrated_and_paraphrase_degradation_confirmed | 0.0010 | 0.0050 |
| P2-F2 | H1b (Authentic PointerHead kev_fitted)        | kill   | pointer_head_architectural_boundary                   | n/a    | n/a    |
| P2-F3 | H2 (D-QATS)                                   | kill   | dqats_kill_criterion_triggered                        | 0.0010 | 0.0050 |
| P2-F4 | H3a (SS-MCP ESL Fairness + Negative Control)  | kill   | ss_mcp_kill_criterion_triggered                       | 1.0000 | 1.0000 |
| P2-F5 | H3b (PS-WCP / Composed SS-WCP Shift Coverage) | fail   | ps_wcp_below_pass_threshold                           | 0.0010 | 0.0050 |
| P2-F6 | H4 (Manifold Contraction Physics Booster)     | kill   | latency_unjustified_kill                              | 0.0010 | 0.0050 |
| P2-F7 | Engineering & Phase 1 Preservation Gate       | fail   | engineering_check_failed                              | n/a    | n/a    |

- **What each reported gate p-value actually tests:**
  - `P2-F1`: two-sided `source_id`-clustered bootstrap difference in `ECE_db` (`eval_dipper_paraphrase` minus `eval_clean_id`) on `mbert_large_clean_fit_s42` (does not separately test `risk@1%FPR`; `eval_clean_id` covers ID generators only whereas `eval_dipper_paraphrase` pools ID and OOD generators, combining paraphrase and generator shift; `P2-F1`'s clean-calibration threshold checks `clean_best_ece_db=0.0035` as the minimum over eligible non-barred models rather than primary seed `42` alone).
  - `P2-F2`: threshold-only check on `kev_fitted_clean_fit_s42` vs. `mbert_large_clean_fit_s42` (no hypothesis test).
  - `P2-F3`: two-sided `source_id`-clustered paired bootstrap difference in overall unseen OOD trajectory `ECE_db` (`D-QATS` minus `Global T-scaling`) on `mbert_large_clean_fit_s42` (Global T-scaling fits on clean `calib_fit` only vs. `calib_fit` $\cup$ `calib_traj` for D-QATS, so this test does not isolate dose conditioning alone; does not test Brier, Static QATS, or monotonic abstention in the `5`-test gate family).
  - `P2-F4`: two-sided `source_id`-clustered paired bootstrap difference in pooled ESL-only human FPR (`ss_mcp_h3a` minus `global_split`) on `mbert_large_clean_fit_s42` (identically zero under `K = 1`; no paired test against `length_mcp_2505_05084` is archived).
  - `P2-F5`: two-sided `source_id`-clustered paired bootstrap difference in selective-classification `AURC` (`ss_wcp_full` minus `MahalanobisOODGate`, both scoring shared D-QATS probabilities `p_for_h3` at Global T-scaling's `tau_cal` rather than D-QATS's own 1%-FPR threshold `tau_dq`, so AURC compares selective-confidence ranking only under that fixed archived rule) on the 100%-shifted stream (`rate_100pct`) for `mbert_large_clean_fit_s42` (tests `rate_100pct` AURC only, not stream coverage).
  - `P2-F6`: two-sided `source_id`-clustered paired bootstrap difference in `eval_vel` paraphrase `ECE_db` (`vel - base = +0.0069`); when `vel - base > 0` (`+0.0069` on the archived run), rejection reflects a small adverse worsening of paraphrase `ECE_db`, not an improvement, and does not test ESL FPR.
  - `P2-F7`: deterministic engineering and preservation checks (no hypothesis test; archived `pytest_passed=true` is a retrospective receipt added in `0bbd5da` without an archived test log, distinct from running `pytest` on the current checkout).

### 1.1 Complete Holm-Bonferroni Diagnostic Family

| Confirmatory Test                                           | Raw p  | Adjusted p (Holm) | Reject |
| ----------------------------------------------------------- | ------ | ----------------- | ------ |
| `deberta_large_clean_fit_s1337:dipper_vs_clean_ece`         | 0.4158 | 1.0000            | false  |
| `deberta_large_clean_fit_s1337:dqats_vs_sqats_ece`          | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s1337:dqats_vs_tscale_brier`       | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s1337:dqats_vs_tscale_ece`         | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s1337:ss_mcp_vs_global_esl_fpr`    | 1.0000 | 1.0000            | false  |
| `deberta_large_clean_fit_s1337:ss_wcp_vs_mahal_aurc_100pct` | 0.0500 | 1.0000            | false  |
| `deberta_large_clean_fit_s2026:dipper_vs_clean_ece`         | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s2026:dqats_vs_sqats_ece`          | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s2026:dqats_vs_tscale_brier`       | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s2026:dqats_vs_tscale_ece`         | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s2026:ss_mcp_vs_global_esl_fpr`    | 1.0000 | 1.0000            | false  |
| `deberta_large_clean_fit_s2026:ss_wcp_vs_mahal_aurc_100pct` | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s42:dipper_vs_clean_ece`           | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s42:dqats_vs_sqats_ece`            | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s42:dqats_vs_tscale_brier`         | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s42:dqats_vs_tscale_ece`           | 0.0010 | 0.1139            | false  |
| `deberta_large_clean_fit_s42:ss_mcp_vs_global_esl_fpr`      | 1.0000 | 1.0000            | false  |
| `deberta_large_clean_fit_s42:ss_wcp_vs_mahal_aurc_100pct`   | 0.3328 | 1.0000            | false  |
| `deberta_large_para_aug_s42:dipper_vs_clean_ece`            | 0.0010 | 0.1139            | false  |
| `deberta_large_para_aug_s42:dqats_vs_sqats_ece`             | 0.4148 | 1.0000            | false  |
| `deberta_large_para_aug_s42:dqats_vs_tscale_brier`          | 0.0010 | 0.1139            | false  |
| `deberta_large_para_aug_s42:dqats_vs_tscale_ece`            | 0.0010 | 0.1139            | false  |
| `deberta_large_para_aug_s42:ss_mcp_vs_global_esl_fpr`       | 1.0000 | 1.0000            | false  |
| `deberta_large_para_aug_s42:ss_wcp_vs_mahal_aurc_100pct`    | 0.0010 | 0.1139            | false  |
| `ext_desklib:dqats_vs_sqats_ece`                            | 0.0010 | 0.1139            | false  |
| `ext_desklib:dqats_vs_tscale_brier`                         | 0.0010 | 0.1139            | false  |
| `ext_desklib:dqats_vs_tscale_ece`                           | 0.0010 | 0.1139            | false  |
| `ext_desklib:ss_mcp_vs_global_esl_fpr`                      | 1.0000 | 1.0000            | false  |
| `ext_desklib:ss_wcp_vs_mahal_aurc_100pct`                   | 0.0010 | 0.1139            | false  |
| `ext_radar:dipper_vs_clean_ece`                             | 0.0010 | 0.1139            | false  |
| `ext_radar:dqats_vs_sqats_ece`                              | 0.0060 | 0.2459            | false  |
| `ext_radar:dqats_vs_tscale_brier`                           | 0.3588 | 1.0000            | false  |
| `ext_radar:dqats_vs_tscale_ece`                             | 0.0110 | 0.4398            | false  |
| `ext_radar:ss_mcp_vs_global_esl_fpr`                        | 1.0000 | 1.0000            | false  |
| `ext_radar:ss_wcp_vs_mahal_aurc_100pct`                     | 0.0010 | 0.1139            | false  |
| `h4_velocity:vel_vs_base_para_ece`                          | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s1337:dipper_vs_clean_ece`            | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s1337:dqats_vs_sqats_ece`             | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s1337:dqats_vs_tscale_brier`          | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s1337:dqats_vs_tscale_ece`            | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s1337:ss_mcp_vs_global_esl_fpr`       | 1.0000 | 1.0000            | false  |
| `kev_fitted_clean_fit_s1337:ss_wcp_vs_mahal_aurc_100pct`    | 0.1189 | 1.0000            | false  |
| `kev_fitted_clean_fit_s2026:dipper_vs_clean_ece`            | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s2026:dqats_vs_sqats_ece`             | 0.1279 | 1.0000            | false  |
| `kev_fitted_clean_fit_s2026:dqats_vs_tscale_brier`          | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s2026:dqats_vs_tscale_ece`            | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s2026:ss_mcp_vs_global_esl_fpr`       | 1.0000 | 1.0000            | false  |
| `kev_fitted_clean_fit_s2026:ss_wcp_vs_mahal_aurc_100pct`    | 0.0130 | 0.5067            | false  |
| `kev_fitted_clean_fit_s42:dipper_vs_clean_ece`              | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s42:dqats_vs_sqats_ece`               | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s42:dqats_vs_tscale_brier`            | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s42:dqats_vs_tscale_ece`              | 0.0010 | 0.1139            | false  |
| `kev_fitted_clean_fit_s42:ss_mcp_vs_global_esl_fpr`         | 1.0000 | 1.0000            | false  |
| `kev_fitted_clean_fit_s42:ss_wcp_vs_mahal_aurc_100pct`      | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s1337:dipper_vs_clean_ece`             | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s1337:dqats_vs_sqats_ece`              | 0.5457 | 1.0000            | false  |
| `kev_fitted_para_aug_s1337:dqats_vs_tscale_brier`           | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s1337:dqats_vs_tscale_ece`             | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s1337:ss_mcp_vs_global_esl_fpr`        | 1.0000 | 1.0000            | false  |
| `kev_fitted_para_aug_s1337:ss_wcp_vs_mahal_aurc_100pct`     | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s2026:dipper_vs_clean_ece`             | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s2026:dqats_vs_sqats_ece`              | 0.3328 | 1.0000            | false  |
| `kev_fitted_para_aug_s2026:dqats_vs_tscale_brier`           | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s2026:dqats_vs_tscale_ece`             | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s2026:ss_mcp_vs_global_esl_fpr`        | 1.0000 | 1.0000            | false  |
| `kev_fitted_para_aug_s2026:ss_wcp_vs_mahal_aurc_100pct`     | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s42:dipper_vs_clean_ece`               | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s42:dqats_vs_sqats_ece`                | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s42:dqats_vs_tscale_brier`             | 0.0010 | 0.1139            | false  |
| `kev_fitted_para_aug_s42:dqats_vs_tscale_ece`               | 0.1489 | 1.0000            | false  |
| `kev_fitted_para_aug_s42:ss_mcp_vs_global_esl_fpr`          | 1.0000 | 1.0000            | false  |
| `kev_fitted_para_aug_s42:ss_wcp_vs_mahal_aurc_100pct`       | 0.6577 | 1.0000            | false  |
| `mbert_large_clean_fit_s1337:dipper_vs_clean_ece`           | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s1337:dqats_vs_sqats_ece`            | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s1337:dqats_vs_tscale_brier`         | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s1337:dqats_vs_tscale_ece`           | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s1337:ss_mcp_vs_global_esl_fpr`      | 1.0000 | 1.0000            | false  |
| `mbert_large_clean_fit_s1337:ss_wcp_vs_mahal_aurc_100pct`   | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s2026:dipper_vs_clean_ece`           | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s2026:dqats_vs_sqats_ece`            | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s2026:dqats_vs_tscale_brier`         | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s2026:dqats_vs_tscale_ece`           | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s2026:ss_mcp_vs_global_esl_fpr`      | 1.0000 | 1.0000            | false  |
| `mbert_large_clean_fit_s2026:ss_wcp_vs_mahal_aurc_100pct`   | 0.7586 | 1.0000            | false  |
| `mbert_large_clean_fit_s42:dipper_vs_clean_ece`             | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s42:dqats_vs_sqats_ece`              | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s42:dqats_vs_tscale_brier`           | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s42:dqats_vs_tscale_ece`             | 0.0010 | 0.1139            | false  |
| `mbert_large_clean_fit_s42:ss_mcp_vs_global_esl_fpr`        | 1.0000 | 1.0000            | false  |
| `mbert_large_clean_fit_s42:ss_wcp_vs_mahal_aurc_100pct`     | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s1337:dipper_vs_clean_ece`            | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s1337:dqats_vs_sqats_ece`             | 0.0190 | 0.7216            | false  |
| `mbert_large_para_aug_s1337:dqats_vs_tscale_brier`          | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s1337:dqats_vs_tscale_ece`            | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s1337:ss_mcp_vs_global_esl_fpr`       | 1.0000 | 1.0000            | false  |
| `mbert_large_para_aug_s1337:ss_wcp_vs_mahal_aurc_100pct`    | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s2026:dipper_vs_clean_ece`            | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s2026:dqats_vs_sqats_ece`             | 0.8286 | 1.0000            | false  |
| `mbert_large_para_aug_s2026:dqats_vs_tscale_brier`          | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s2026:dqats_vs_tscale_ece`            | 0.0740 | 1.0000            | false  |
| `mbert_large_para_aug_s2026:ss_mcp_vs_global_esl_fpr`       | 1.0000 | 1.0000            | false  |
| `mbert_large_para_aug_s2026:ss_wcp_vs_mahal_aurc_100pct`    | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s42:dipper_vs_clean_ece`              | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s42:dqats_vs_sqats_ece`               | 0.1609 | 1.0000            | false  |
| `mbert_large_para_aug_s42:dqats_vs_tscale_brier`            | 0.0010 | 0.1139            | false  |
| `mbert_large_para_aug_s42:dqats_vs_tscale_ece`              | 0.5247 | 1.0000            | false  |
| `mbert_large_para_aug_s42:ss_mcp_vs_global_esl_fpr`         | 1.0000 | 1.0000            | false  |
| `mbert_large_para_aug_s42:ss_wcp_vs_mahal_aurc_100pct`      | 0.0010 | 0.1139            | false  |
| `zs_surprisal:dipper_vs_clean_ece`                          | 0.0010 | 0.1139            | false  |
| `zs_surprisal:dqats_vs_sqats_ece`                           | 0.0010 | 0.1139            | false  |
| `zs_surprisal:dqats_vs_tscale_brier`                        | 0.0010 | 0.1139            | false  |
| `zs_surprisal:dqats_vs_tscale_ece`                          | 0.2979 | 1.0000            | false  |
| `zs_surprisal:ss_mcp_vs_global_esl_fpr`                     | 1.0000 | 1.0000            | false  |
| `zs_surprisal:ss_wcp_vs_mahal_aurc_100pct`                  | 0.2449 | 1.0000            | false  |

---

## 2. Pillar 1 (H1): Scale Replication, Authentic `kev_fitted` & Dual Unicode Policy

- **Gate `P2-F1` (H1a Scale Replication):** status `pass` (`p_raw=0.0010`, `p_holm=0.0050`, reason: `clean_calibrated_and_paraphrase_degradation_confirmed`).
  - `P2-F1` clean-calibration check (`clean_best_ece_db`): `0.0035` (minimum clean ID `ECE_db` across all eligible non-barred models; remaining `P2-F1` metrics and p-value use primary seed `42` below).
  - Primary `ModernBERT-large` (`mbert_large_clean_fit_s42`): clean ID (`eval_clean_id`, ID generators only) `ECE_db=0.0040`, `AUROC=0.9991`, transferred `risk@1%FPR=0.0098`, `TPR@1%FPR=0.9892`; clean OOD `ECE_db=0.0049`, `TPR@1%FPR=0.9898`; unseen DIPPER paraphrase (`eval_dipper_paraphrase`, mixed ID + OOD generators) `ECE_db=0.2553`, transferred `risk@1%FPR=0.3082`, `TPR@1%FPR=0.6609`; MAGE OOD `ECE_db=0.2703`, `TPR@1%FPR=0.8440`.
- **Gate `P2-F2` (H1b Authentic `kev_fitted`):** status `kill` (reason: `pointer_head_architectural_boundary`; threshold check on code-default seed-42 primary run; `s1337` clean `ECE_db=0.0045` and `s2026` clean `ECE_db=0.0220` clear `<= 0.05`).
  - Primary `kev_fitted` (`kev_fitted_clean_fit_s42`): clean ID `AUROC=0.9958`, `ECE_db=0.0527`, clean OOD `TPR@1%FPR=0.9673`, OOD TPR gap vs. `ModernBERT-large` (`mbert - kev`): `0.0225`.
  - **W3/W4 Execution Provenance Note:** `w3_train_encoders.py` and `w4_train_kev.py` apply hardware-adaptive runtime caps (`max_length`, batch/accumulation sizing, and wall-clock training guards), and `w4_train_kev.py` loads `jaredpalmer/kev-0.8b` weights via `strict=False` warm-start inside a `try/except` block. Archived `metadata_json` confirms `max_length=1024` for `mbert_large_clean_fit_s2026` and `512` for the other five `ModernBERT-large` and four `DeBERTa-v3-large` runs, but omits GPU class, effective batch size, step completion / wall-clock guard status, W4 `max_length`, and warm-start matched-key counts; whether any run experienced training truncation or partial warm-start loading is therefore unrecorded rather than established.
- **Contamination Bar:** Runs flagged `barred_from_raid_ood_claims=true` (`ext_desklib`) are excluded from all RAID OOD headlines, Figure 1, and Gates `P2-F1`/`P2-F2`, and are evaluated OOD strictly on unseen paraphrasers (`OLMo-2` / `Mistral`), ESL corpora, and `MAGE`.

### 2.1 Multi-Seed Aggregated Summary (Mean ± Std Across Seeds)

| Model Group               | Seeds            | RAID Barred?       | Clean ID ECE_db (mean ± std) | Clean OOD ECE_db (mean ± std) | DIPPER ECE_db (mean ± std) | MAGE ECE_db (mean ± std) | D-QATS OOD ECE (mean ± std) | SS-MCP Worst ESL FPR (mean ± std) | SS-WCP Cov 100% (mean ± std) |
| ------------------------- | ---------------- | ------------------ | ---------------------------- | ----------------------------- | -------------------------- | ------------------------ | --------------------------- | --------------------------------- | ---------------------------- |
| `deberta_large_clean_fit` | 3 (42,1337,2026) | no                 | 0.0892 ± 0.0471              | 0.0918 ± 0.0422               | 0.1043 ± 0.0578            | 0.2832 ± 0.0280          | 0.2618 ± 0.0023             | 0.1571 ± 0.0459                   | 0.6273 ± 0.0501              |
| `deberta_large_para_aug`  | 1 (42)           | no                 | 0.0954 ± 0.0000              | 0.0958 ± 0.0000               | 0.0700 ± 0.0000            | 0.3274 ± 0.0000          | 0.1881 ± 0.0000             | 0.3961 ± 0.0000                   | 0.7811 ± 0.0000              |
| `ext_desklib`             | 1                | YES (RAID-trained) | 0.0062 ± 0.0000              | BARRED                        | BARRED                     | 0.1132 ± 0.0000          | 0.2470 ± 0.0000             | 0.2857 ± 0.0000                   | 0.6282 ± 0.0000              |
| `ext_radar`               | 1                | no                 | 0.1435 ± 0.0000              | 0.1462 ± 0.0000               | 0.2073 ± 0.0000            | 0.1778 ± 0.0000          | 0.0567 ± 0.0000             | 0.5364 ± 0.0000                   | 0.8821 ± 0.0000              |
| `kev_fitted_clean_fit`    | 3 (42,1337,2026) | no                 | 0.0264 ± 0.0244              | 0.0260 ± 0.0264               | 0.2748 ± 0.1381            | 0.1841 ± 0.0089          | 0.1983 ± 0.0633             | 0.9424 ± 0.0096                   | 0.5680 ± 0.0812              |
| `kev_fitted_para_aug`     | 3 (42,1337,2026) | no                 | 0.0096 ± 0.0027              | 0.0122 ± 0.0060               | 0.1912 ± 0.0054            | 0.1910 ± 0.0046          | 0.0934 ± 0.0397             | 0.7207 ± 0.2972                   | 0.7282 ± 0.0601              |
| `mbert_large_clean_fit`   | 3 (42,1337,2026) | no                 | 0.0052 ± 0.0014              | 0.0081 ± 0.0036               | 0.2749 ± 0.0170            | 0.2638 ± 0.0179          | 0.1894 ± 0.0176             | 0.9467 ± 0.0020                   | 0.6125 ± 0.0312              |
| `mbert_large_para_aug`    | 3 (42,1337,2026) | no                 | 0.0049 ± 0.0012              | 0.0071 ± 0.0015               | 0.1868 ± 0.0490            | 0.2117 ± 0.0121          | 0.0684 ± 0.0357             | 0.8614 ± 0.1061                   | 0.6570 ± 0.0486              |
| `zs_surprisal`            | 1                | no                 | 0.2469 ± 0.0000              | 0.2335 ± 0.0000               | 0.1646 ± 0.0000            | 0.1214 ± 0.0000          | 0.1136 ± 0.0000             | 0.0671 ± 0.0000                   | 0.8804 ± 0.0000              |

### 2.2 Main Backbone & Calibration Table (Per-Run Breakdown)

| Run ID                          | RAID Barred?       | Clean ID ECE_db | Clean OOD ECE_db | DIPPER ECE_db | MAGE ECE_db | Clean ID TPR@1% | DIPPER TPR@1% | MAGE TPR@1% |
| ------------------------------- | ------------------ | --------------- | ---------------- | ------------- | ----------- | --------------- | ------------- | ----------- |
| `deberta_large_clean_fit_s1337` | no                 | 0.0731          | 0.0785           | 0.0689        | 0.2718      | 0.7430          | 0.5886        | 0.4588      |
| `deberta_large_clean_fit_s2026` | no                 | 0.0523          | 0.0578           | 0.0731        | 0.2626      | 0.7328          | 0.6166        | 0.4718      |
| `deberta_large_clean_fit_s42`   | no                 | 0.1423          | 0.1391           | 0.1710        | 0.3151      | 0.8060          | 0.5866        | 0.5016      |
| `deberta_large_para_aug_s42`    | no                 | 0.0954          | 0.0958           | 0.0700        | 0.3274      | 0.8197          | 0.5652        | 0.5188      |
| `ext_desklib`                   | YES (RAID-trained) | 0.0062          | BARRED           | BARRED        | 0.1132      | 0.8715          | BARRED        | 0.8108      |
| `ext_radar`                     | no                 | 0.1435          | 0.1462           | 0.2073        | 0.1778      | 0.2795          | 0.2398        | 0.4986      |
| `kev_fitted_clean_fit_s1337`    | no                 | 0.0045          | 0.0047           | 0.3298        | 0.1944      | 0.9465          | 0.3871        | 0.5052      |
| `kev_fitted_clean_fit_s2026`    | no                 | 0.0220          | 0.0177           | 0.3769        | 0.1798      | 0.9685          | 0.4611        | 0.7838      |
| `kev_fitted_clean_fit_s42`      | no                 | 0.0527          | 0.0556           | 0.1177        | 0.1782      | 0.9460          | 0.4357        | 0.3954      |
| `kev_fitted_para_aug_s1337`     | no                 | 0.0122          | 0.0192           | 0.1868        | 0.1962      | 0.8772          | 0.4818        | 0.5154      |
| `kev_fitted_para_aug_s2026`     | no                 | 0.0096          | 0.0087           | 0.1895        | 0.1885      | 0.9363          | 0.4655        | 0.5982      |
| `kev_fitted_para_aug_s42`       | no                 | 0.0069          | 0.0089           | 0.1972        | 0.1882      | 0.9570          | 0.5912        | 0.7016      |
| `mbert_large_clean_fit_s1337`   | no                 | 0.0067          | 0.0119           | 0.2835        | 0.2775      | 0.9788          | 0.5743        | 0.7632      |
| `mbert_large_clean_fit_s2026`   | no                 | 0.0048          | 0.0075           | 0.2858        | 0.2435      | 0.9878          | 0.5860        | 0.7644      |
| `mbert_large_clean_fit_s42`     | no                 | 0.0040          | 0.0049           | 0.2553        | 0.2703      | 0.9892          | 0.6609        | 0.8440      |
| `mbert_large_para_aug_s1337`    | no                 | 0.0035          | 0.0057           | 0.2389        | 0.1998      | 0.9768          | 0.5632        | 0.7058      |
| `mbert_large_para_aug_s2026`    | no                 | 0.0055          | 0.0069           | 0.1800        | 0.2240      | 0.9768          | 0.5914        | 0.6284      |
| `mbert_large_para_aug_s42`      | no                 | 0.0056          | 0.0087           | 0.1416        | 0.2112      | 0.9848          | 0.6603        | 0.7376      |
| `zs_surprisal`                  | no                 | 0.2469          | 0.2335           | 0.1646        | 0.1214      | 0.4750          | 0.5558        | 0.2874      |

### 2.3 Dual Raw vs. Inference-NFKC Unicode Normalization Audit (`arXiv:2610.00883` Policy)

Per the recorded P0-2 policy (`train_normalize: false`), training never applies Unicode normalization to prevent the 35.4% duplicate-sibling collapse reported by `DeBERTa-ConPara` (`arXiv:2610.00883`). Primary `ModernBERT-large` (`mbert_large_clean_fit_s42`) shifts from raw `homoglyph` `TPR@1%FPR=0.7529` to inference-NFKC `0.7543`, and from raw `zero_width_space` `TPR@1%FPR=0.3200` to inference-NFKC `0.9957`.

| Run ID                          | Attack           | Raw ECE_db | NFKC ECE_db | Delta ECE_db | Raw TPR@1% | NFKC TPR@1% | Delta TPR@1% |
| ------------------------------- | ---------------- | ---------- | ----------- | ------------ | ---------- | ----------- | ------------ |
| `deberta_large_clean_fit_s1337` | homoglyph        | 0.1799     | 0.1803      | 0.0004       | 0.0029     | 0.0029      | 0.0000       |
| `deberta_large_clean_fit_s1337` | zero_width_space | 0.0791     | 0.0464      | -0.0327      | 0.0000     | 0.7757      | 0.7757       |
| `deberta_large_clean_fit_s1337` | combined         | 0.0862     | 0.0744      | -0.0118      | 0.0014     | 0.3893      | 0.3879       |
| `deberta_large_clean_fit_s2026` | homoglyph        | 0.2001     | 0.2010      | 0.0009       | 0.0014     | 0.0014      | 0.0000       |
| `deberta_large_clean_fit_s2026` | zero_width_space | 0.0177     | 0.0243      | 0.0067       | 0.0000     | 0.7543      | 0.7543       |
| `deberta_large_clean_fit_s2026` | combined         | 0.0891     | 0.0900      | 0.0009       | 0.0007     | 0.3779      | 0.3771       |
| `deberta_large_clean_fit_s42`   | homoglyph        | 0.1577     | 0.1572      | -0.0006      | 0.0043     | 0.0043      | 0.0000       |
| `deberta_large_clean_fit_s42`   | zero_width_space | 0.0404     | 0.0909      | 0.0505       | 0.0000     | 0.8029      | 0.8029       |
| `deberta_large_clean_fit_s42`   | combined         | 0.0685     | 0.0649      | -0.0036      | 0.0021     | 0.4036      | 0.4014       |
| `deberta_large_para_aug_s42`    | homoglyph        | 0.0766     | 0.0765      | -0.0001      | 0.0857     | 0.0857      | 0.0000       |
| `deberta_large_para_aug_s42`    | zero_width_space | 0.0980     | 0.0574      | -0.0406      | 0.0086     | 0.8386      | 0.8300       |
| `deberta_large_para_aug_s42`    | combined         | 0.0791     | 0.0666      | -0.0125      | 0.0471     | 0.4621      | 0.4150       |
| `ext_desklib`                   | homoglyph        | 0.2204     | 0.2194      | -0.0011      | 0.9057     | 0.9029      | -0.0029      |
| `ext_desklib`                   | zero_width_space | 0.2314     | 0.0151      | -0.2162      | 0.9114     | 0.9086      | -0.0029      |
| `ext_desklib`                   | combined         | 0.2273     | 0.1091      | -0.1181      | 0.9086     | 0.9057      | -0.0029      |
| `ext_radar`                     | homoglyph        | 0.2101     | 0.2099      | -0.0002      | 0.0029     | 0.0029      | 0.0000       |
| `ext_radar`                     | zero_width_space | 0.0871     | 0.1841      | 0.0970       | 0.0014     | 0.3014      | 0.3000       |
| `ext_radar`                     | combined         | 0.1513     | 0.1983      | 0.0470       | 0.0021     | 0.1521      | 0.1500       |
| `kev_fitted_clean_fit_s1337`    | homoglyph        | 0.0648     | 0.0627      | -0.0022      | 0.8043     | 0.8057      | 0.0014       |
| `kev_fitted_clean_fit_s1337`    | zero_width_space | 0.1121     | 0.0130      | -0.0991      | 0.8586     | 0.9557      | 0.0971       |
| `kev_fitted_clean_fit_s1337`    | combined         | 0.0899     | 0.0315      | -0.0584      | 0.8314     | 0.8807      | 0.0493       |
| `kev_fitted_clean_fit_s2026`    | homoglyph        | 0.0750     | 0.0760      | 0.0010       | 0.8700     | 0.8700      | 0.0000       |
| `kev_fitted_clean_fit_s2026`    | zero_width_space | 0.0547     | 0.0247      | -0.0301      | 0.9657     | 0.9671      | 0.0014       |
| `kev_fitted_clean_fit_s2026`    | combined         | 0.0595     | 0.0509      | -0.0086      | 0.9179     | 0.9186      | 0.0007       |
| `kev_fitted_clean_fit_s42`      | homoglyph        | 0.1765     | 0.1764      | -0.0001      | 0.6729     | 0.6729      | 0.0000       |
| `kev_fitted_clean_fit_s42`      | zero_width_space | 0.2572     | 0.0398      | -0.2174      | 0.1629     | 0.9500      | 0.7871       |
| `kev_fitted_clean_fit_s42`      | combined         | 0.2185     | 0.1103      | -0.1082      | 0.4179     | 0.8114      | 0.3936       |
| `kev_fitted_para_aug_s1337`     | homoglyph        | 0.1213     | 0.1212      | -0.0001      | 0.2386     | 0.2386      | 0.0000       |
| `kev_fitted_para_aug_s1337`     | zero_width_space | 0.1984     | 0.0129      | -0.1855      | 0.1971     | 0.8757      | 0.6786       |
| `kev_fitted_para_aug_s1337`     | combined         | 0.1424     | 0.0663      | -0.0760      | 0.2179     | 0.5571      | 0.3393       |
| `kev_fitted_para_aug_s2026`     | homoglyph        | 0.0392     | 0.0400      | 0.0007       | 0.7714     | 0.7743      | 0.0029       |
| `kev_fitted_para_aug_s2026`     | zero_width_space | 0.1296     | 0.0092      | -0.1204      | 0.5486     | 0.9429      | 0.3943       |
| `kev_fitted_para_aug_s2026`     | combined         | 0.0567     | 0.0205      | -0.0362      | 0.6600     | 0.8586      | 0.1986       |
| `kev_fitted_para_aug_s42`       | homoglyph        | 0.0615     | 0.0593      | -0.0022      | 0.8800     | 0.8786      | -0.0014      |
| `kev_fitted_para_aug_s42`       | zero_width_space | 0.2488     | 0.0087      | -0.2401      | 0.9357     | 0.9743      | 0.0386       |
| `kev_fitted_para_aug_s42`       | combined         | 0.1421     | 0.0292      | -0.1130      | 0.9079     | 0.9264      | 0.0186       |
| `mbert_large_clean_fit_s1337`   | homoglyph        | 0.0947     | 0.0937      | -0.0010      | 0.9529     | 0.9529      | 0.0000       |
| `mbert_large_clean_fit_s1337`   | zero_width_space | 0.1465     | 0.0097      | -0.1368      | 0.4586     | 0.9871      | 0.5286       |
| `mbert_large_clean_fit_s1337`   | combined         | 0.0611     | 0.0505      | -0.0106      | 0.7057     | 0.9700      | 0.2643       |
| `mbert_large_clean_fit_s2026`   | homoglyph        | 0.1876     | 0.1875      | -0.0001      | 0.9857     | 0.9857      | 0.0000       |
| `mbert_large_clean_fit_s2026`   | zero_width_space | 0.0737     | 0.0103      | -0.0634      | 0.8557     | 0.9900      | 0.1343       |
| `mbert_large_clean_fit_s2026`   | combined         | 0.1013     | 0.0948      | -0.0065      | 0.9207     | 0.9879      | 0.0671       |
| `mbert_large_clean_fit_s42`     | homoglyph        | 0.1496     | 0.1489      | -0.0008      | 0.7529     | 0.7543      | 0.0014       |
| `mbert_large_clean_fit_s42`     | zero_width_space | 0.2734     | 0.0095      | -0.2638      | 0.3200     | 0.9957      | 0.6757       |
| `mbert_large_clean_fit_s42`     | combined         | 0.2085     | 0.0705      | -0.1380      | 0.5364     | 0.8750      | 0.3386       |
| `mbert_large_para_aug_s1337`    | homoglyph        | 0.1602     | 0.1602      | 0.0000       | 0.9643     | 0.9643      | 0.0000       |
| `mbert_large_para_aug_s1337`    | zero_width_space | 0.1538     | 0.0105      | -0.1433      | 0.3357     | 0.9857      | 0.6500       |
| `mbert_large_para_aug_s1337`    | combined         | 0.1160     | 0.0807      | -0.0353      | 0.6500     | 0.9750      | 0.3250       |
| `mbert_large_para_aug_s2026`    | homoglyph        | 0.1131     | 0.1140      | 0.0010       | 0.6671     | 0.6671      | 0.0000       |
| `mbert_large_para_aug_s2026`    | zero_width_space | 0.5553     | 0.0079      | -0.5473      | 0.0014     | 0.9786      | 0.9771       |
| `mbert_large_para_aug_s2026`    | combined         | 0.3239     | 0.0582      | -0.2657      | 0.3343     | 0.8229      | 0.4886       |
| `mbert_large_para_aug_s42`      | homoglyph        | 0.1156     | 0.1157      | 0.0001       | 0.6814     | 0.6814      | 0.0000       |
| `mbert_large_para_aug_s42`      | zero_width_space | 0.3649     | 0.0083      | -0.3566      | 0.1143     | 0.9957      | 0.8814       |
| `mbert_large_para_aug_s42`      | combined         | 0.2407     | 0.0566      | -0.1841      | 0.3979     | 0.8386      | 0.4407       |
| `zs_surprisal`                  | homoglyph        | 0.2032     | 0.2032      | 0.0000       | 0.0829     | 0.0829      | 0.0000       |
| `zs_surprisal`                  | zero_width_space | 0.1470     | 0.2245      | 0.0775       | 0.3171     | 0.4986      | 0.1814       |
| `zs_surprisal`                  | combined         | 0.1789     | 0.1840      | 0.0051       | 0.2000     | 0.2907      | 0.0907       |

---

## 3. Pillar 2 (H2): Bidirectional Multi-Dose Paraphrase Survival (k = 0 to 4) & D-QATS

- **Gate `P2-F3` (H2 D-QATS):** status `kill` (`p_raw=0.0010`, `p_holm=0.0050`, reason: `dqats_kill_criterion_triggered`).
- **Calibration-Split Scope & Same-Data Comparators:** Global T-scaling is fitted strictly on clean `calib_fit`, whereas D-QATS and the other recalibrators (`platt`, `dirichlet`, `isotonic`, `spline`, `static_qats`) are fitted on `calib_fit` $\cup$ `calib_traj`. The `0.2106` relative OOD `ECE_db` reduction vs. Global T-scaling is therefore not attributable solely to dose conditioning. On the same `calib_fit` $\cup$ `calib_traj` split, D-QATS (`0.2097`) improves `0.0222` over Static QATS (`0.2145`) while lagging shift-blind Platt (`0.1303`), spline (`0.1250`), and isotonic (`0.1268`) recalibration (as well as Dirichlet; see table below).
- **Primary Run (`mbert_large_clean_fit_s42`) Cross-Paraphraser OOD Summary (`OLMo-2-7B` + `Mistral-7B-v0.3`):**
  - Overall OOD trajectory `ECE_db`: Global T-scaling (`calib_fit` only) `0.2657` vs. same-split (`calib_fit` $\cup$ `calib_traj`) Static QATS `0.2145`, Platt `0.1303`, spline `0.1250`, isotonic `0.1268`, and D-QATS `0.2097` (relative reduction vs. Global T-scaling: `0.2106`; vs. Static QATS: `0.0222`).
  - Overall OOD trajectory Brier: Global T-scaling `0.2713` vs. D-QATS `0.2169` (relative reduction: `0.2006`).
  - Dose transfer Spearman $\rho$: `0.1436`; clean ID `ECE_db` drift: `0.0799`; monotonic abstention at $k \in \{1, 2\}$ (`risk@cov0.8 < risk@cov1.0`): `true`.
  - D-QATS `ECE_db` by dose ($k = 0, 1, 2, 3, 4$): `0.0860` / `0.2280` / `0.2274` / `0.2280` / `0.2316` (Global T-scaling: `0.0047` / `0.2837` / `0.2929` / `0.3030` / `0.3120`).

| Run ID                          | Calibrator    | OOD ECE_db | OOD Brier | k0 ECE | k1 ECE | k2 ECE | k3 ECE | k4 ECE | Risk@1.0 | Risk@0.8 | Clean ECE | Dose rho |
| ------------------------------- | ------------- | ---------- | --------- | ------ | ------ | ------ | ------ | ------ | -------- | -------- | --------- | -------- |
| `deberta_large_clean_fit_s1337` | global_tscale | 0.3721     | 0.3524    | 0.0840 | 0.3955 | 0.4050 | 0.4126 | 0.4155 | 0.2632   | 0.2977   | 0.0731    | n/a      |
| `deberta_large_clean_fit_s1337` | platt         | 0.2386     | 0.2520    | 0.0458 | 0.2585 | 0.2674 | 0.2773 | 0.2796 | 0.2632   | 0.2765   | 0.0483    | n/a      |
| `deberta_large_clean_fit_s1337` | dirichlet     | 0.2394     | 0.2528    | 0.0372 | 0.2594 | 0.2683 | 0.2783 | 0.2809 | 0.2632   | 0.2768   | 0.0472    | n/a      |
| `deberta_large_clean_fit_s1337` | isotonic      | 0.2391     | 0.2398    | 0.0442 | 0.2584 | 0.2691 | 0.2776 | 0.2803 | 0.2491   | 0.2535   | 0.0506    | n/a      |
| `deberta_large_clean_fit_s1337` | spline        | 0.2373     | 0.2499    | 0.0383 | 0.2571 | 0.2662 | 0.2755 | 0.2779 | 0.2632   | 0.2768   | 0.0499    | n/a      |
| `deberta_large_clean_fit_s1337` | static_qats   | 0.3083     | 0.2901    | 0.1206 | 0.3253 | 0.3341 | 0.3409 | 0.3428 | 0.2448   | 0.2696   | 0.1140    | n/a      |
| `deberta_large_clean_fit_s1337` | dqats         | 0.2641     | 0.2613    | 0.1102 | 0.2817 | 0.2844 | 0.2813 | 0.2848 | 0.3007   | 0.3252   | 0.0986    | 0.1842   |
| `deberta_large_clean_fit_s2026` | global_tscale | 0.3780     | 0.3639    | 0.0587 | 0.4030 | 0.4141 | 0.4230 | 0.4266 | 0.2902   | 0.3294   | 0.0523    | n/a      |
| `deberta_large_clean_fit_s2026` | platt         | 0.2469     | 0.2627    | 0.0547 | 0.2649 | 0.2789 | 0.2907 | 0.2936 | 0.2902   | 0.3133   | 0.0628    | n/a      |
| `deberta_large_clean_fit_s2026` | dirichlet     | 0.2479     | 0.2643    | 0.0500 | 0.2663 | 0.2801 | 0.2911 | 0.2948 | 0.2902   | 0.3136   | 0.0593    | n/a      |
| `deberta_large_clean_fit_s2026` | isotonic      | 0.2465     | 0.2487    | 0.0601 | 0.2629 | 0.2767 | 0.2887 | 0.2917 | 0.2797   | 0.3018   | 0.0636    | n/a      |
| `deberta_large_clean_fit_s2026` | spline        | 0.2458     | 0.2609    | 0.0520 | 0.2636 | 0.2773 | 0.2892 | 0.2918 | 0.2902   | 0.3138   | 0.0648    | n/a      |
| `deberta_large_clean_fit_s2026` | static_qats   | 0.3010     | 0.2907    | 0.0990 | 0.3182 | 0.3283 | 0.3365 | 0.3381 | 0.2744   | 0.2977   | 0.1058    | n/a      |
| `deberta_large_clean_fit_s2026` | dqats         | 0.2596     | 0.2624    | 0.0981 | 0.2790 | 0.2812 | 0.2792 | 0.2830 | 0.2951   | 0.3105   | 0.0922    | 0.2014   |
| `deberta_large_clean_fit_s42`   | global_tscale | 0.3895     | 0.3685    | 0.1497 | 0.4143 | 0.4166 | 0.4217 | 0.4225 | 0.2694   | 0.3075   | 0.1423    | n/a      |
| `deberta_large_clean_fit_s42`   | platt         | 0.2259     | 0.2397    | 0.0453 | 0.2487 | 0.2506 | 0.2600 | 0.2602 | 0.2694   | 0.2848   | 0.0492    | n/a      |
| `deberta_large_clean_fit_s42`   | dirichlet     | 0.2279     | 0.2387    | 0.0333 | 0.2525 | 0.2539 | 0.2603 | 0.2627 | 0.2694   | 0.2840   | 0.0468    | n/a      |
| `deberta_large_clean_fit_s42`   | isotonic      | 0.2016     | 0.2084    | 0.0328 | 0.2278 | 0.2247 | 0.2314 | 0.2318 | 0.2513   | 0.2577   | 0.0399    | n/a      |
| `deberta_large_clean_fit_s42`   | spline        | 0.2233     | 0.2349    | 0.0391 | 0.2477 | 0.2499 | 0.2543 | 0.2575 | 0.2694   | 0.2846   | 0.0442    | n/a      |
| `deberta_large_clean_fit_s42`   | static_qats   | 0.2966     | 0.2698    | 0.1926 | 0.3135 | 0.3122 | 0.3140 | 0.3147 | 0.2694   | 0.3075   | 0.1789    | n/a      |
| `deberta_large_clean_fit_s42`   | dqats         | 0.2618     | 0.2501    | 0.1809 | 0.2803 | 0.2737 | 0.2668 | 0.2691 | 0.2343   | 0.2510   | 0.1657    | 0.1821   |
| `deberta_large_para_aug_s42`    | global_tscale | 0.1980     | 0.1955    | 0.1006 | 0.2223 | 0.2070 | 0.2028 | 0.2045 | 0.1933   | 0.1917   | 0.0954    | n/a      |
| `deberta_large_para_aug_s42`    | platt         | 0.0958     | 0.1450    | 0.0139 | 0.1132 | 0.1086 | 0.0999 | 0.1002 | 0.1933   | 0.1617   | 0.0166    | n/a      |
| `deberta_large_para_aug_s42`    | dirichlet     | 0.0919     | 0.1439    | 0.0173 | 0.1097 | 0.1018 | 0.0963 | 0.0961 | 0.1933   | 0.1598   | 0.0148    | n/a      |
| `deberta_large_para_aug_s42`    | isotonic      | 0.0882     | 0.1419    | 0.0122 | 0.1067 | 0.0964 | 0.0908 | 0.0930 | 0.1968   | 0.1614   | 0.0140    | n/a      |
| `deberta_large_para_aug_s42`    | spline        | 0.0940     | 0.1442    | 0.0164 | 0.1119 | 0.1076 | 0.0980 | 0.0970 | 0.1933   | 0.1614   | 0.0163    | n/a      |
| `deberta_large_para_aug_s42`    | static_qats   | 0.1892     | 0.1857    | 0.1084 | 0.2104 | 0.1959 | 0.1917 | 0.1911 | 0.1933   | 0.1917   | 0.1034    | n/a      |
| `deberta_large_para_aug_s42`    | dqats         | 0.1881     | 0.1851    | 0.1082 | 0.2107 | 0.1964 | 0.1900 | 0.1935 | 0.1984   | 0.1982   | 0.1035    | 0.1431   |
| `ext_desklib`                   | global_tscale | 0.2926     | 0.2842    | 0.0110 | 0.3143 | 0.3192 | 0.3360 | 0.3378 | 0.3034   | 0.3173   | 0.0062    | n/a      |
| `ext_desklib`                   | platt         | 0.2014     | 0.2185    | 0.0480 | 0.2182 | 0.2180 | 0.2358 | 0.2374 | 0.3034   | 0.2714   | 0.0499    | n/a      |
| `ext_desklib`                   | dirichlet     | 0.2075     | 0.2229    | 0.0421 | 0.2254 | 0.2259 | 0.2432 | 0.2449 | 0.3034   | 0.2812   | 0.0432    | n/a      |
| `ext_desklib`                   | isotonic      | 0.2013     | 0.2167    | 0.0426 | 0.2194 | 0.2196 | 0.2346 | 0.2374 | 0.3028   | 0.2898   | 0.0413    | n/a      |
| `ext_desklib`                   | spline        | 0.2015     | 0.2182    | 0.0507 | 0.2185 | 0.2182 | 0.2357 | 0.2376 | 0.3034   | 0.2739   | 0.0502    | n/a      |
| `ext_desklib`                   | static_qats   | 0.2588     | 0.2501    | 0.0667 | 0.2766 | 0.2790 | 0.2937 | 0.2953 | 0.3034   | 0.3173   | 0.0617    | n/a      |
| `ext_desklib`                   | dqats         | 0.2470     | 0.2366    | 0.0710 | 0.2671 | 0.2651 | 0.2747 | 0.2763 | 0.2839   | 0.3054   | 0.0624    | 0.1325   |
| `ext_radar`                     | global_tscale | 0.0478     | 0.1897    | 0.1230 | 0.0566 | 0.0333 | 0.0310 | 0.0325 | 0.3801   | 0.3314   | 0.1435    | n/a      |
| `ext_radar`                     | platt         | 0.1425     | 0.2075    | 0.0545 | 0.1362 | 0.1516 | 0.1572 | 0.1654 | 0.3801   | 0.3791   | 0.0573    | n/a      |
| `ext_radar`                     | dirichlet     | 0.1475     | 0.2103    | 0.0511 | 0.1422 | 0.1573 | 0.1638 | 0.1721 | 0.3801   | 0.3879   | 0.0426    | n/a      |
| `ext_radar`                     | isotonic      | 0.1491     | 0.2107    | 0.0496 | 0.1452 | 0.1604 | 0.1651 | 0.1750 | 0.3847   | 0.3948   | 0.0383    | n/a      |
| `ext_radar`                     | spline        | 0.1442     | 0.2080    | 0.0564 | 0.1384 | 0.1538 | 0.1597 | 0.1677 | 0.3801   | 0.3835   | 0.0509    | n/a      |
| `ext_radar`                     | static_qats   | 0.0519     | 0.1896    | 0.1230 | 0.0552 | 0.0414 | 0.0369 | 0.0367 | 0.3801   | 0.3314   | 0.1381    | n/a      |
| `ext_radar`                     | dqats         | 0.0567     | 0.1892    | 0.1242 | 0.0594 | 0.0484 | 0.0478 | 0.0504 | 0.3883   | 0.3353   | 0.1440    | 0.1536   |
| `kev_fitted_clean_fit_s1337`    | global_tscale | 0.2579     | 0.2636    | 0.0040 | 0.2747 | 0.2846 | 0.2955 | 0.3010 | 0.2963   | 0.2848   | 0.0045    | n/a      |
| `kev_fitted_clean_fit_s1337`    | platt         | 0.1608     | 0.2131    | 0.0626 | 0.1740 | 0.1793 | 0.1843 | 0.1870 | 0.2963   | 0.2432   | 0.0662    | n/a      |
| `kev_fitted_clean_fit_s1337`    | dirichlet     | 0.1805     | 0.2205    | 0.0518 | 0.1955 | 0.2032 | 0.2116 | 0.2154 | 0.2963   | 0.2633   | 0.0563    | n/a      |
| `kev_fitted_clean_fit_s1337`    | isotonic      | 0.1744     | 0.2162    | 0.0542 | 0.1906 | 0.1967 | 0.2040 | 0.2068 | 0.2805   | 0.2560   | 0.0554    | n/a      |
| `kev_fitted_clean_fit_s1337`    | spline        | 0.1646     | 0.2142    | 0.0596 | 0.1782 | 0.1840 | 0.1901 | 0.1922 | 0.2963   | 0.2472   | 0.0640    | n/a      |
| `kev_fitted_clean_fit_s1337`    | static_qats   | 0.2190     | 0.2343    | 0.0715 | 0.2355 | 0.2424 | 0.2501 | 0.2531 | 0.2963   | 0.2848   | 0.0704    | n/a      |
| `kev_fitted_clean_fit_s1337`    | dqats         | 0.2072     | 0.2239    | 0.0673 | 0.2240 | 0.2284 | 0.2317 | 0.2349 | 0.2955   | 0.2832   | 0.0656    | 0.1478   |
| `kev_fitted_clean_fit_s2026`    | global_tscale | 0.1737     | 0.2197    | 0.0188 | 0.1820 | 0.1852 | 0.2037 | 0.2035 | 0.2819   | 0.2247   | 0.0220    | n/a      |
| `kev_fitted_clean_fit_s2026`    | platt         | 0.1213     | 0.1953    | 0.0689 | 0.1282 | 0.1295 | 0.1386 | 0.1405 | 0.2819   | 0.2221   | 0.0715    | n/a      |
| `kev_fitted_clean_fit_s2026`    | dirichlet     | 0.1419     | 0.2021    | 0.0453 | 0.1551 | 0.1578 | 0.1654 | 0.1684 | 0.2819   | 0.2286   | 0.0526    | n/a      |
| `kev_fitted_clean_fit_s2026`    | isotonic      | 0.1458     | 0.1988    | 0.0424 | 0.1636 | 0.1658 | 0.1705 | 0.1721 | 0.2807   | 0.2304   | 0.0466    | n/a      |
| `kev_fitted_clean_fit_s2026`    | spline        | 0.1234     | 0.1953    | 0.0641 | 0.1342 | 0.1391 | 0.1381 | 0.1428 | 0.2819   | 0.2225   | 0.0682    | n/a      |
| `kev_fitted_clean_fit_s2026`    | static_qats   | 0.1317     | 0.2012    | 0.0594 | 0.1506 | 0.1460 | 0.1484 | 0.1469 | 0.2819   | 0.2247   | 0.0644    | n/a      |
| `kev_fitted_clean_fit_s2026`    | dqats         | 0.1310     | 0.1987    | 0.0548 | 0.1507 | 0.1419 | 0.1372 | 0.1375 | 0.2874   | 0.2285   | 0.0588    | 0.1676   |
| `kev_fitted_clean_fit_s42`      | global_tscale | 0.3479     | 0.3248    | 0.0618 | 0.3736 | 0.3788 | 0.3881 | 0.3905 | 0.2639   | 0.2971   | 0.0527    | n/a      |
| `kev_fitted_clean_fit_s42`      | platt         | 0.1615     | 0.2094    | 0.0562 | 0.1801 | 0.1783 | 0.1876 | 0.1876 | 0.2639   | 0.2356   | 0.0637    | n/a      |
| `kev_fitted_clean_fit_s42`      | dirichlet     | 0.1780     | 0.2156    | 0.0476 | 0.1970 | 0.1979 | 0.2085 | 0.2099 | 0.2639   | 0.2505   | 0.0555    | n/a      |
| `kev_fitted_clean_fit_s42`      | isotonic      | 0.1721     | 0.2137    | 0.0532 | 0.1918 | 0.1931 | 0.2040 | 0.2051 | 0.2635   | 0.2539   | 0.0543    | n/a      |
| `kev_fitted_clean_fit_s42`      | spline        | 0.1629     | 0.2104    | 0.0534 | 0.1813 | 0.1800 | 0.1892 | 0.1889 | 0.2639   | 0.2378   | 0.0614    | n/a      |
| `kev_fitted_clean_fit_s42`      | static_qats   | 0.2795     | 0.2741    | 0.1306 | 0.3002 | 0.3027 | 0.3086 | 0.3109 | 0.2639   | 0.2971   | 0.1246    | n/a      |
| `kev_fitted_clean_fit_s42`      | dqats         | 0.2566     | 0.2575    | 0.1161 | 0.2777 | 0.2762 | 0.2759 | 0.2785 | 0.3167   | 0.3578   | 0.1120    | 0.1542   |
| `kev_fitted_para_aug_s1337`     | global_tscale | 0.0635     | 0.1284    | 0.0170 | 0.0702 | 0.0689 | 0.0664 | 0.0645 | 0.2067   | 0.1559   | 0.0122    | n/a      |
| `kev_fitted_para_aug_s1337`     | platt         | 0.0486     | 0.1260    | 0.0247 | 0.0621 | 0.0525 | 0.0524 | 0.0451 | 0.2067   | 0.1565   | 0.0228    | n/a      |
| `kev_fitted_para_aug_s1337`     | dirichlet     | 0.0498     | 0.1262    | 0.0239 | 0.0633 | 0.0544 | 0.0547 | 0.0470 | 0.2067   | 0.1565   | 0.0216    | n/a      |
| `kev_fitted_para_aug_s1337`     | isotonic      | 0.0484     | 0.1257    | 0.0241 | 0.0650 | 0.0472 | 0.0493 | 0.0428 | 0.2094   | 0.1504   | 0.0215    | n/a      |
| `kev_fitted_para_aug_s1337`     | spline        | 0.0485     | 0.1259    | 0.0255 | 0.0616 | 0.0529 | 0.0547 | 0.0443 | 0.2067   | 0.1564   | 0.0231    | n/a      |
| `kev_fitted_para_aug_s1337`     | static_qats   | 0.0476     | 0.1254    | 0.0231 | 0.0596 | 0.0505 | 0.0456 | 0.0443 | 0.2067   | 0.1559   | 0.0233    | n/a      |
| `kev_fitted_para_aug_s1337`     | dqats         | 0.0485     | 0.1256    | 0.0248 | 0.0619 | 0.0518 | 0.0418 | 0.0426 | 0.2013   | 0.1500   | 0.0228    | 0.2176   |
| `kev_fitted_para_aug_s2026`     | global_tscale | 0.1188     | 0.1423    | 0.0078 | 0.1377 | 0.1321 | 0.1237 | 0.1295 | 0.1628   | 0.1357   | 0.0096    | n/a      |
| `kev_fitted_para_aug_s2026`     | platt         | 0.0840     | 0.1293    | 0.0101 | 0.1007 | 0.0943 | 0.0830 | 0.0893 | 0.1628   | 0.1227   | 0.0143    | n/a      |
| `kev_fitted_para_aug_s2026`     | dirichlet     | 0.0748     | 0.1267    | 0.0166 | 0.0918 | 0.0837 | 0.0722 | 0.0773 | 0.1628   | 0.1185   | 0.0155    | n/a      |
| `kev_fitted_para_aug_s2026`     | isotonic      | 0.0671     | 0.1248    | 0.0072 | 0.0895 | 0.0754 | 0.0627 | 0.0648 | 0.1660   | 0.1101   | 0.0123    | n/a      |
| `kev_fitted_para_aug_s2026`     | spline        | 0.0811     | 0.1283    | 0.0084 | 0.0990 | 0.0911 | 0.0779 | 0.0859 | 0.1628   | 0.1214   | 0.0135    | n/a      |
| `kev_fitted_para_aug_s2026`     | static_qats   | 0.1082     | 0.1375    | 0.0139 | 0.1296 | 0.1224 | 0.1131 | 0.1142 | 0.1628   | 0.1357   | 0.0142    | n/a      |
| `kev_fitted_para_aug_s2026`     | dqats         | 0.1078     | 0.1371    | 0.0173 | 0.1284 | 0.1221 | 0.1121 | 0.1133 | 0.1630   | 0.1363   | 0.0141    | 0.2497   |
| `kev_fitted_para_aug_s42`       | global_tscale | 0.1169     | 0.1537    | 0.0114 | 0.1382 | 0.1255 | 0.1220 | 0.1253 | 0.1781   | 0.1471   | 0.0069    | n/a      |
| `kev_fitted_para_aug_s42`       | platt         | 0.0679     | 0.1357    | 0.0280 | 0.0898 | 0.0731 | 0.0713 | 0.0679 | 0.1781   | 0.1278   | 0.0272    | n/a      |
| `kev_fitted_para_aug_s42`       | dirichlet     | 0.0759     | 0.1378    | 0.0227 | 0.0966 | 0.0825 | 0.0794 | 0.0770 | 0.1781   | 0.1309   | 0.0238    | n/a      |
| `kev_fitted_para_aug_s42`       | isotonic      | 0.0815     | 0.1348    | 0.0201 | 0.1024 | 0.0923 | 0.0813 | 0.0833 | 0.1778   | 0.1259   | 0.0203    | n/a      |
| `kev_fitted_para_aug_s42`       | spline        | 0.0675     | 0.1354    | 0.0290 | 0.0893 | 0.0724 | 0.0692 | 0.0649 | 0.1781   | 0.1278   | 0.0280    | n/a      |
| `kev_fitted_para_aug_s42`       | static_qats   | 0.1199     | 0.1466    | 0.0321 | 0.1444 | 0.1321 | 0.1224 | 0.1236 | 0.1781   | 0.1471   | 0.0270    | n/a      |
| `kev_fitted_para_aug_s42`       | dqats         | 0.1238     | 0.1470    | 0.0330 | 0.1480 | 0.1364 | 0.1263 | 0.1282 | 0.1794   | 0.1490   | 0.0270    | 0.2112   |
| `mbert_large_clean_fit_s1337`   | global_tscale | 0.2384     | 0.2555    | 0.0086 | 0.2564 | 0.2592 | 0.2765 | 0.2803 | 0.2748   | 0.2688   | 0.0067    | n/a      |
| `mbert_large_clean_fit_s1337`   | platt         | 0.1470     | 0.1995    | 0.0676 | 0.1589 | 0.1556 | 0.1697 | 0.1658 | 0.2748   | 0.2201   | 0.0754    | n/a      |
| `mbert_large_clean_fit_s1337`   | dirichlet     | 0.1489     | 0.2016    | 0.0495 | 0.1604 | 0.1644 | 0.1804 | 0.1843 | 0.2748   | 0.2344   | 0.0525    | n/a      |
| `mbert_large_clean_fit_s1337`   | isotonic      | 0.1435     | 0.1852    | 0.0438 | 0.1595 | 0.1586 | 0.1667 | 0.1740 | 0.2633   | 0.2327   | 0.0491    | n/a      |
| `mbert_large_clean_fit_s1337`   | spline        | 0.1453     | 0.1989    | 0.0690 | 0.1576 | 0.1550 | 0.1644 | 0.1680 | 0.2748   | 0.2215   | 0.0754    | n/a      |
| `mbert_large_clean_fit_s1337`   | static_qats   | 0.1866     | 0.2028    | 0.0676 | 0.2030 | 0.2043 | 0.2103 | 0.2117 | 0.2748   | 0.2311   | 0.0668    | n/a      |
| `mbert_large_clean_fit_s1337`   | dqats         | 0.1788     | 0.1982    | 0.0653 | 0.1963 | 0.1950 | 0.1979 | 0.2013 | 0.2741   | 0.2352   | 0.0637    | 0.1550   |
| `mbert_large_clean_fit_s2026`   | global_tscale | 0.2282     | 0.2460    | 0.0075 | 0.2401 | 0.2476 | 0.2590 | 0.2652 | 0.2731   | 0.2495   | 0.0048    | n/a      |
| `mbert_large_clean_fit_s2026`   | platt         | 0.1448     | 0.1929    | 0.0452 | 0.1454 | 0.1517 | 0.1687 | 0.1776 | 0.2731   | 0.2055   | 0.0561    | n/a      |
| `mbert_large_clean_fit_s2026`   | dirichlet     | 0.1371     | 0.1933    | 0.0401 | 0.1442 | 0.1544 | 0.1641 | 0.1699 | 0.2731   | 0.2142   | 0.0466    | n/a      |
| `mbert_large_clean_fit_s2026`   | isotonic      | 0.1205     | 0.1816    | 0.0363 | 0.1356 | 0.1326 | 0.1425 | 0.1459 | 0.2646   | 0.2076   | 0.0437    | n/a      |
| `mbert_large_clean_fit_s2026`   | spline        | 0.1430     | 0.1921    | 0.0457 | 0.1420 | 0.1498 | 0.1676 | 0.1763 | 0.2731   | 0.2058   | 0.0574    | n/a      |
| `mbert_large_clean_fit_s2026`   | static_qats   | 0.1840     | 0.2090    | 0.0786 | 0.2005 | 0.1993 | 0.2013 | 0.2047 | 0.2731   | 0.2462   | 0.0768    | n/a      |
| `mbert_large_clean_fit_s2026`   | dqats         | 0.1798     | 0.2054    | 0.0786 | 0.1968 | 0.1934 | 0.1944 | 0.1957 | 0.2732   | 0.2431   | 0.0744    | 0.1432   |
| `mbert_large_clean_fit_s42`     | global_tscale | 0.2657     | 0.2713    | 0.0047 | 0.2837 | 0.2929 | 0.3030 | 0.3120 | 0.3008   | 0.2696   | 0.0040    | n/a      |
| `mbert_large_clean_fit_s42`     | platt         | 0.1303     | 0.1836    | 0.0477 | 0.1409 | 0.1432 | 0.1584 | 0.1570 | 0.3008   | 0.2156   | 0.0558    | n/a      |
| `mbert_large_clean_fit_s42`     | dirichlet     | 0.1408     | 0.1869    | 0.0388 | 0.1523 | 0.1557 | 0.1683 | 0.1705 | 0.3008   | 0.2124   | 0.0488    | n/a      |
| `mbert_large_clean_fit_s42`     | isotonic      | 0.1268     | 0.1741    | 0.0426 | 0.1377 | 0.1445 | 0.1438 | 0.1543 | 0.2946   | 0.2174   | 0.0479    | n/a      |
| `mbert_large_clean_fit_s42`     | spline        | 0.1250     | 0.1819    | 0.0488 | 0.1363 | 0.1393 | 0.1547 | 0.1528 | 0.3008   | 0.2155   | 0.0572    | n/a      |
| `mbert_large_clean_fit_s42`     | static_qats   | 0.2145     | 0.2215    | 0.0866 | 0.2320 | 0.2326 | 0.2350 | 0.2403 | 0.3008   | 0.2647   | 0.0859    | n/a      |
| `mbert_large_clean_fit_s42`     | dqats         | 0.2097     | 0.2169    | 0.0860 | 0.2280 | 0.2274 | 0.2280 | 0.2316 | 0.3013   | 0.2647   | 0.0839    | 0.1436   |
| `mbert_large_para_aug_s1337`    | global_tscale | 0.0554     | 0.1116    | 0.0048 | 0.0608 | 0.0541 | 0.0640 | 0.0603 | 0.1481   | 0.0883   | 0.0035    | n/a      |
| `mbert_large_para_aug_s1337`    | platt         | 0.0484     | 0.1120    | 0.0110 | 0.0571 | 0.0541 | 0.0531 | 0.0543 | 0.1481   | 0.0939   | 0.0086    | n/a      |
| `mbert_large_para_aug_s1337`    | dirichlet     | 0.0530     | 0.1129    | 0.0104 | 0.0608 | 0.0598 | 0.0570 | 0.0564 | 0.1481   | 0.0950   | 0.0075    | n/a      |
| `mbert_large_para_aug_s1337`    | isotonic      | 0.0490     | 0.1132    | 0.0100 | 0.0621 | 0.0562 | 0.0460 | 0.0517 | 0.1496   | 0.0971   | 0.0089    | n/a      |
| `mbert_large_para_aug_s1337`    | spline        | 0.0484     | 0.1120    | 0.0110 | 0.0570 | 0.0540 | 0.0530 | 0.0541 | 0.1481   | 0.0939   | 0.0086    | n/a      |
| `mbert_large_para_aug_s1337`    | static_qats   | 0.0339     | 0.1085    | 0.0090 | 0.0375 | 0.0308 | 0.0424 | 0.0397 | 0.1481   | 0.0883   | 0.0088    | n/a      |
| `mbert_large_para_aug_s1337`    | dqats         | 0.0309     | 0.1083    | 0.0072 | 0.0320 | 0.0287 | 0.0381 | 0.0369 | 0.1483   | 0.0876   | 0.0082    | 0.2378   |
| `mbert_large_para_aug_s2026`    | global_tscale | 0.0832     | 0.1297    | 0.0060 | 0.0954 | 0.0900 | 0.0911 | 0.0892 | 0.1615   | 0.1154   | 0.0055    | n/a      |
| `mbert_large_para_aug_s2026`    | platt         | 0.0535     | 0.1204    | 0.0057 | 0.0613 | 0.0581 | 0.0634 | 0.0590 | 0.1615   | 0.1052   | 0.0089    | n/a      |
| `mbert_large_para_aug_s2026`    | dirichlet     | 0.0645     | 0.1221    | 0.0061 | 0.0743 | 0.0696 | 0.0723 | 0.0686 | 0.1615   | 0.1069   | 0.0064    | n/a      |
| `mbert_large_para_aug_s2026`    | isotonic      | 0.0550     | 0.1200    | 0.0037 | 0.0702 | 0.0644 | 0.0616 | 0.0568 | 0.1621   | 0.1073   | 0.0078    | n/a      |
| `mbert_large_para_aug_s2026`    | spline        | 0.0537     | 0.1205    | 0.0061 | 0.0622 | 0.0588 | 0.0653 | 0.0593 | 0.1615   | 0.1056   | 0.0088    | n/a      |
| `mbert_large_para_aug_s2026`    | static_qats   | 0.0723     | 0.1259    | 0.0133 | 0.0892 | 0.0798 | 0.0717 | 0.0719 | 0.1615   | 0.1154   | 0.0100    | n/a      |
| `mbert_large_para_aug_s2026`    | dqats         | 0.0720     | 0.1259    | 0.0131 | 0.0899 | 0.0794 | 0.0711 | 0.0719 | 0.1617   | 0.1154   | 0.0099    | 0.2100   |
| `mbert_large_para_aug_s42`      | global_tscale | 0.1052     | 0.1392    | 0.0054 | 0.1174 | 0.1118 | 0.1178 | 0.1180 | 0.1693   | 0.1249   | 0.0056    | n/a      |
| `mbert_large_para_aug_s42`      | platt         | 0.0616     | 0.1214    | 0.0086 | 0.0725 | 0.0635 | 0.0642 | 0.0700 | 0.1693   | 0.1056   | 0.0102    | n/a      |
| `mbert_large_para_aug_s42`      | dirichlet     | 0.0696     | 0.1230    | 0.0070 | 0.0796 | 0.0732 | 0.0746 | 0.0810 | 0.1693   | 0.1076   | 0.0078    | n/a      |
| `mbert_large_para_aug_s42`      | isotonic      | 0.0682     | 0.1215    | 0.0056 | 0.0798 | 0.0697 | 0.0709 | 0.0779 | 0.1627   | 0.1139   | 0.0080    | n/a      |
| `mbert_large_para_aug_s42`      | spline        | 0.0614     | 0.1214    | 0.0086 | 0.0724 | 0.0635 | 0.0645 | 0.0694 | 0.1693   | 0.1056   | 0.0104    | n/a      |
| `mbert_large_para_aug_s42`      | static_qats   | 0.1017     | 0.1329    | 0.0152 | 0.1197 | 0.1110 | 0.1063 | 0.1078 | 0.1693   | 0.1249   | 0.0126    | n/a      |
| `mbert_large_para_aug_s42`      | dqats         | 0.1021     | 0.1327    | 0.0142 | 0.1204 | 0.1111 | 0.1087 | 0.1086 | 0.1694   | 0.1252   | 0.0125    | 0.2200   |
| `zs_surprisal`                  | global_tscale | 0.0981     | 0.2464    | 0.2540 | 0.1029 | 0.0857 | 0.0901 | 0.0925 | 0.4283   | 0.3882   | 0.2469    | n/a      |
| `zs_surprisal`                  | platt         | 0.1443     | 0.2463    | 0.2529 | 0.1493 | 0.1314 | 0.1199 | 0.1125 | 0.4283   | 0.4520   | 0.2430    | n/a      |
| `zs_surprisal`                  | dirichlet     | 0.0547     | 0.2284    | 0.1622 | 0.0568 | 0.0442 | 0.0375 | 0.0186 | 0.4283   | 0.4409   | 0.1400    | n/a      |
| `zs_surprisal`                  | isotonic      | 0.0240     | 0.2241    | 0.1024 | 0.0302 | 0.0302 | 0.0280 | 0.0446 | 0.4299   | 0.4127   | 0.0692    | n/a      |
| `zs_surprisal`                  | spline        | 0.0426     | 0.2264    | 0.1471 | 0.0492 | 0.0235 | 0.0150 | 0.0113 | 0.4283   | 0.4370   | 0.1257    | n/a      |
| `zs_surprisal`                  | static_qats   | 0.1209     | 0.2394    | 0.1557 | 0.1106 | 0.1252 | 0.1321 | 0.1356 | 0.4283   | 0.3882   | 0.1718    | n/a      |
| `zs_surprisal`                  | dqats         | 0.1136     | 0.2388    | 0.1506 | 0.1043 | 0.1187 | 0.1261 | 0.1292 | 0.4280   | 0.3871   | 0.1534    | 0.1483   |

![Figure 2: Bidirectional Multi-Dose Paraphrase Survival Curves (k=0..4) with Semantic Cosine Similarity](../../results/phase2/figures/fig2_recursive_survival.png)

---

## 4. Pillar 3 (H3a): Style-Stratified Mondrian (`SS-MCP`) ESL Fairness & Negative Control

- **Gate `P2-F4` (H3a `SS-MCP` ESL Fairness + Negative Control):** status `kill` (`p_raw=1.0000`, `p_holm=1.0000`, reason: `ss_mcp_kill_criterion_triggered`). The archived p-value compares `SS-MCP` with `global_split`; no paired test against `length_mcp_2505_05084` is recorded.
- **Pipeline Kill, `calib_fit` vs. Registered `calib_conf` Floor, & Shared H3 Probabilities:** Although `PREREGISTRATION_P2.md` registered `min_human_stratum_size >= 250` on `calib_conf` (`2,952` clean human rows), Stage W7 enforced it on the smaller `calib_fit` split (`2,028` clean human rows), collapsing `SS-MCP` to `K = 1` across `19` of `19` evaluated runs and matching `global_split` worst-group ESL FPR in `19` of `19` runs. **`P2-F4` is therefore a pipeline kill and the multistratum effect of active style stratification is not evaluable — not evidence against active style stratification.** In addition, all five conformal variants consume shared D-QATS probabilities `p_for_h3`, limiting causal attribution between D-QATS and conformal defenses.
- **Primary Run (`mbert_large_clean_fit_s42`) Headlines ($\alpha = 0.01$, Stage-1 selected `K = 1`):**
  - Worst-group ESL FPR: Global Split `0.9477` vs. `length_mcp_2505_05084` (length-binned, abstaining `SSWCP` proxy, not standalone forced-binary `LengthBinnedMCP` of `arXiv:2505.05084`) `0.7104` vs. `SS-MCP` `0.9477` (worst group: `ellipse_ell`).
  - Native-Academic Negative Control (`PERSUADE 2.0` native `0.9655` + `LOCNESS N.dev` `0.5400` + RAID `abstracts`/`poetry` `0.0087`): composite abstention rate `0.0004`, composite FPR `0.7847` (vs. `length_mcp_2505_05084` `0.3566`).
  - Signed vs. clipped reference gap, `length_mcp_2505_05084` proxy behavior & essay-domain overflagging: signed ESL-minus-native gap (`ellipse_ell` minus `persuade_native`) is `-0.0178` for `SS-MCP` (clipped `ref_gap` `0.0000`) vs. `+0.2724` (clipped `0.2724`) for `length_mcp_2505_05084`; relative gap reduction is `0.0000`. Because `persuade_native` native student essays are flagged at `0.9655` while RAID `abstracts`/`poetry` stays at `0.0087`, this primary-run failure reflects essay-domain overflagging rather than evidence of ESL-specific harm exceeding native student writers. In Stage W7, `length_mcp_2505_05084` runs through abstaining class-conditional `SSWCP(use_length_mcp=True)` rather than forced-binary `LengthBinnedMCP`; it recorded lower worst-group ESL and negative-control FPR alongside small-bin unbounded quantiles (`tau = +inf`) and elevated abstention (reported descriptively, without claiming a causal explanation).
  - Clean AI TPR loss: `0.0000`; `perplexity_misspelling` extra FN: `0.0000`.

| Run ID                          | Variant               | K_sel | Worst ESL Grp | Worst ESL FPR | Max-Min Gap | Ref Gap | ESL Abstain | NegCtrl Abstain | NegCtrl FPR | Clean AI TPR |
| ------------------------------- | --------------------- | ----- | ------------- | ------------- | ----------- | ------- | ----------- | --------------- | ----------- | ------------ |
| `deberta_large_clean_fit_s1337` | global_split          | 1     | cefr_C_edited | 0.1688        | 0.1488      | 0.0496  | 0.7277      | 0.7529          | 0.0993      | 0.7135       |
| `deberta_large_clean_fit_s1337` | length_mcp_2505_05084 | len   | cefr_C_edited | 0.1247        | 0.1170      | 0.0812  | 0.8245      | 0.8675          | 0.0371      | 0.6449       |
| `deberta_large_clean_fit_s1337` | ss_mcp_h3a            | 1     | cefr_C_edited | 0.1688        | 0.1488      | 0.0496  | 0.7277      | 0.7529          | 0.0993      | 0.7135       |
| `deberta_large_clean_fit_s1337` | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0701        | 0.0701      | 0.0489  | 0.9627      | 0.8874          | 0.0199      | 0.7077       |
| `deberta_large_clean_fit_s1337` | ss_wcp_full           | 1     | cefr_C_edited | 0.0701        | 0.0701      | 0.0489  | 0.9627      | 0.8874          | 0.0199      | 0.7077       |
| `deberta_large_clean_fit_s2026` | global_split          | 1     | cefr_C_edited | 0.1961        | 0.1761      | 0.0621  | 0.7097      | 0.7414          | 0.1106      | 0.6986       |
| `deberta_large_clean_fit_s2026` | length_mcp_2505_05084 | len   | cefr_C_edited | 0.1805        | 0.1805      | 0.1345  | 0.8049      | 0.8548          | 0.0387      | 0.6418       |
| `deberta_large_clean_fit_s2026` | ss_mcp_h3a            | 1     | cefr_C_edited | 0.1961        | 0.1761      | 0.0621  | 0.7097      | 0.7414          | 0.1106      | 0.6986       |
| `deberta_large_clean_fit_s2026` | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0169        | 0.0169      | 0.0124  | 0.9667      | 0.9319          | 0.0050      | 0.5389       |
| `deberta_large_clean_fit_s2026` | ss_wcp_full           | 1     | cefr_C_edited | 0.0169        | 0.0169      | 0.0124  | 0.9667      | 0.9319          | 0.0050      | 0.5389       |
| `deberta_large_clean_fit_s42`   | global_split          | 1     | cefr_C_edited | 0.1065        | 0.1065      | 0.0522  | 0.3611      | 0.3943          | 0.0465      | 0.7820       |
| `deberta_large_clean_fit_s42`   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.1117        | 0.1117      | 0.1019  | 0.5544      | 0.5824          | 0.0101      | 0.7110       |
| `deberta_large_clean_fit_s42`   | ss_mcp_h3a            | 1     | cefr_C_edited | 0.1065        | 0.1065      | 0.0522  | 0.3611      | 0.3943          | 0.0465      | 0.7820       |
| `deberta_large_clean_fit_s42`   | ps_wcp_h3b            | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1062  | 0.7131      | 0.8073          | 0.0582      | 0.8337       |
| `deberta_large_clean_fit_s42`   | ss_wcp_full           | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1062  | 0.7131      | 0.8073          | 0.0582      | 0.8337       |
| `deberta_large_para_aug_s42`    | global_split          | 1     | cefr_C_edited | 0.3961        | 0.3723      | 0.1376  | 0.7064      | 0.6033          | 0.2139      | 0.8300       |
| `deberta_large_para_aug_s42`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.3519        | 0.3436      | 0.2122  | 0.7812      | 0.7410          | 0.1162      | 0.7761       |
| `deberta_large_para_aug_s42`    | ss_mcp_h3a            | 1     | cefr_C_edited | 0.3961        | 0.3723      | 0.1376  | 0.7064      | 0.6033          | 0.2139      | 0.8300       |
| `deberta_large_para_aug_s42`    | ps_wcp_h3b            | 1     | cefr_C_edited | 0.2987        | 0.2924      | 0.1260  | 0.8428      | 0.7016          | 0.1436      | 0.7804       |
| `deberta_large_para_aug_s42`    | ss_wcp_full           | 1     | cefr_C_edited | 0.2987        | 0.2924      | 0.1260  | 0.8428      | 0.7016          | 0.1436      | 0.7804       |
| `ext_desklib`                   | global_split          | 1     | cefr_C_edited | 0.2857        | 0.2857      | 0.2762  | 0.4836      | 0.4495          | 0.0097      | 0.8844       |
| `ext_desklib`                   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.2247        | 0.2198      | 0.2152  | 0.7065      | 0.6943          | 0.0093      | 0.7835       |
| `ext_desklib`                   | ss_mcp_h3a            | 1     | cefr_C_edited | 0.2857        | 0.2857      | 0.2762  | 0.4836      | 0.4495          | 0.0097      | 0.8844       |
| `ext_desklib`                   | ps_wcp_h3b            | 1     | cefr_A_edited | 0.4119        | 0.3919      | 0.3841  | 0.6844      | 0.7141          | 0.0266      | 0.9179       |
| `ext_desklib`                   | ss_wcp_full           | 1     | cefr_A_edited | 0.4119        | 0.3919      | 0.3841  | 0.6844      | 0.7141          | 0.0266      | 0.9179       |
| `ext_radar`                     | global_split          | 1     | cefr_A_edited | 0.5364        | 0.5364      | 0.5189  | 0.8851      | 0.9847          | 0.0143      | 0.2534       |
| `ext_radar`                     | length_mcp_2505_05084 | len   | cefr_C_edited | 0.2494        | 0.2294      | 0.1319  | 0.8568      | 0.9017          | 0.0971      | 0.2751       |
| `ext_radar`                     | ss_mcp_h3a            | 1     | cefr_A_edited | 0.5364        | 0.5364      | 0.5189  | 0.8851      | 0.9847          | 0.0143      | 0.2534       |
| `ext_radar`                     | ps_wcp_h3b            | 1     | cefr_A_edited | 0.4063        | 0.4063      | 0.4035  | 0.9295      | 0.9972          | 0.0022      | 0.1396       |
| `ext_radar`                     | ss_wcp_full           | 1     | cefr_A_edited | 0.4063        | 0.4063      | 0.4035  | 0.9295      | 0.9972          | 0.0022      | 0.1396       |
| `kev_fitted_clean_fit_s1337`    | global_split          | 1     | ellipse_ell   | 0.9497        | 0.6820      | 0.0000  | 0.1045      | 0.1079          | 0.7799      | 0.9510       |
| `kev_fitted_clean_fit_s1337`    | length_mcp_2505_05084 | len   | cefr_B_edited | 0.6900        | 0.5700      | 0.2612  | 0.4972      | 0.5505          | 0.3496      | 0.7885       |
| `kev_fitted_clean_fit_s1337`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9497        | 0.6820      | 0.0000  | 0.1045      | 0.1079          | 0.7799      | 0.9510       |
| `kev_fitted_clean_fit_s1337`    | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9178        | 0.7135      | 0.0000  | 0.1958      | 0.1333          | 0.7549      | 0.8995       |
| `kev_fitted_clean_fit_s1337`    | ss_wcp_full           | 1     | ellipse_ell   | 0.9178        | 0.7135      | 0.0000  | 0.1958      | 0.1333          | 0.7549      | 0.8995       |
| `kev_fitted_clean_fit_s2026`    | global_split          | 1     | ellipse_ell   | 0.9460        | 0.7020      | 0.0000  | 0.1180      | 0.0135          | 0.7779      | 0.9711       |
| `kev_fitted_clean_fit_s2026`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6896        | 0.5296      | 0.0796  | 0.3927      | 0.3246          | 0.4932      | 0.9250       |
| `kev_fitted_clean_fit_s2026`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9460        | 0.7020      | 0.0000  | 0.1180      | 0.0135          | 0.7779      | 0.9711       |
| `kev_fitted_clean_fit_s2026`    | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9405        | 0.6995      | 0.0000  | 0.1395      | 0.0115          | 0.7755      | 0.9571       |
| `kev_fitted_clean_fit_s2026`    | ss_wcp_full           | 1     | ellipse_ell   | 0.9405        | 0.6995      | 0.0000  | 0.1395      | 0.0115          | 0.7755      | 0.9571       |
| `kev_fitted_clean_fit_s42`      | global_split          | 1     | ellipse_ell   | 0.9315        | 0.6515      | 0.0253  | 0.1258      | 0.0626          | 0.7340      | 0.8761       |
| `kev_fitted_clean_fit_s42`      | length_mcp_2505_05084 | len   | cefr_B_edited | 0.6709        | 0.6109      | 0.3007  | 0.5027      | 0.5175          | 0.2990      | 0.7069       |
| `kev_fitted_clean_fit_s42`      | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9315        | 0.6515      | 0.0253  | 0.1258      | 0.0626          | 0.7340      | 0.8761       |
| `kev_fitted_clean_fit_s42`      | ps_wcp_h3b            | 1     | ellipse_ell   | 0.0611        | 0.0611      | 0.0148  | 0.9101      | 0.8037          | 0.0377      | 0.6549       |
| `kev_fitted_clean_fit_s42`      | ss_wcp_full           | 1     | ellipse_ell   | 0.0611        | 0.0611      | 0.0148  | 0.9101      | 0.8037          | 0.0377      | 0.6549       |
| `kev_fitted_para_aug_s1337`     | global_split          | 1     | ellipse_ell   | 0.3775        | 0.3175      | 0.0195  | 0.5720      | 0.5075          | 0.2902      | 0.8999       |
| `kev_fitted_para_aug_s1337`     | length_mcp_2505_05084 | len   | cefr_B_edited | 0.3727        | 0.3527      | 0.1482  | 0.6647      | 0.6460          | 0.1822      | 0.8377       |
| `kev_fitted_para_aug_s1337`     | ss_mcp_h3a            | 1     | ellipse_ell   | 0.3775        | 0.3175      | 0.0195  | 0.5720      | 0.5075          | 0.2902      | 0.8999       |
| `kev_fitted_para_aug_s1337`     | ps_wcp_h3b            | 1     | ellipse_ell   | 0.1520        | 0.1520      | 0.0200  | 0.8446      | 0.7477          | 0.1067      | 0.8056       |
| `kev_fitted_para_aug_s1337`     | ss_wcp_full           | 1     | ellipse_ell   | 0.1520        | 0.1520      | 0.0200  | 0.8446      | 0.7477          | 0.1067      | 0.8056       |
| `kev_fitted_para_aug_s2026`     | global_split          | 1     | ellipse_ell   | 0.8886        | 0.7210      | 0.0000  | 0.2203      | 0.0777          | 0.7275      | 0.9486       |
| `kev_fitted_para_aug_s2026`     | length_mcp_2505_05084 | len   | persuade_ell  | 0.6520        | 0.5320      | 0.0483  | 0.3977      | 0.3308          | 0.4877      | 0.9114       |
| `kev_fitted_para_aug_s2026`     | ss_mcp_h3a            | 1     | ellipse_ell   | 0.8886        | 0.7210      | 0.0000  | 0.2203      | 0.0777          | 0.7275      | 0.9486       |
| `kev_fitted_para_aug_s2026`     | ps_wcp_h3b            | 1     | ellipse_ell   | 0.4219        | 0.4548      | 0.0000  | 0.5527      | 0.4031          | 0.3989      | 0.9086       |
| `kev_fitted_para_aug_s2026`     | ss_wcp_full           | 1     | ellipse_ell   | 0.4219        | 0.4548      | 0.0000  | 0.5527      | 0.4031          | 0.3989      | 0.9086       |
| `kev_fitted_para_aug_s42`       | global_split          | 1     | ellipse_ell   | 0.8959        | 0.7047      | 0.0000  | 0.1459      | 0.0673          | 0.7314      | 0.9657       |
| `kev_fitted_para_aug_s42`       | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7299        | 0.5699      | 0.1389  | 0.3864      | 0.3401          | 0.4778      | 0.9209       |
| `kev_fitted_para_aug_s42`       | ss_mcp_h3a            | 1     | ellipse_ell   | 0.8959        | 0.7047      | 0.0000  | 0.1459      | 0.0673          | 0.7314      | 0.9657       |
| `kev_fitted_para_aug_s42`       | ps_wcp_h3b            | 1     | cefr_C_edited | 0.3688        | 0.3488      | 0.0053  | 0.6277      | 0.5026          | 0.2934      | 0.9367       |
| `kev_fitted_para_aug_s42`       | ss_wcp_full           | 1     | cefr_C_edited | 0.3688        | 0.3488      | 0.0053  | 0.6277      | 0.5026          | 0.2934      | 0.9367       |
| `mbert_large_clean_fit_s1337`   | global_split          | 1     | ellipse_ell   | 0.9445        | 0.5840      | 0.0000  | 0.0459      | 0.0079          | 0.7815      | 0.9838       |
| `mbert_large_clean_fit_s1337`   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6325        | 0.4725      | 0.2052  | 0.4572      | 0.4698          | 0.3460      | 0.8197       |
| `mbert_large_clean_fit_s1337`   | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9445        | 0.5840      | 0.0000  | 0.0459      | 0.0079          | 0.7815      | 0.9838       |
| `mbert_large_clean_fit_s1337`   | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9418        | 0.6438      | 0.0000  | 0.0818      | 0.0060          | 0.7807      | 0.9832       |
| `mbert_large_clean_fit_s1337`   | ss_wcp_full           | 1     | ellipse_ell   | 0.9418        | 0.6438      | 0.0000  | 0.0818      | 0.0060          | 0.7807      | 0.9832       |
| `mbert_large_clean_fit_s2026`   | global_split          | 1     | ellipse_ell   | 0.9480        | 0.6655      | 0.0000  | 0.0324      | 0.0040          | 0.7819      | 0.9906       |
| `mbert_large_clean_fit_s2026`   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6558        | 0.4958      | 0.2101  | 0.4133      | 0.4416          | 0.3613      | 0.9100       |
| `mbert_large_clean_fit_s2026`   | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9480        | 0.6655      | 0.0000  | 0.0324      | 0.0040          | 0.7819      | 0.9906       |
| `mbert_large_clean_fit_s2026`   | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9423        | 0.7445      | 0.0000  | 0.1094      | 0.0143          | 0.7797      | 0.9856       |
| `mbert_large_clean_fit_s2026`   | ss_wcp_full           | 1     | ellipse_ell   | 0.9423        | 0.7445      | 0.0000  | 0.1094      | 0.0143          | 0.7797      | 0.9856       |
| `mbert_large_clean_fit_s42`     | global_split          | 1     | ellipse_ell   | 0.9477        | 0.4255      | 0.0000  | 0.0031      | 0.0004          | 0.7847      | 0.9895       |
| `mbert_large_clean_fit_s42`     | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7104        | 0.4904      | 0.2724  | 0.3996      | 0.4460          | 0.3566      | 0.8995       |
| `mbert_large_clean_fit_s42`     | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9477        | 0.4255      | 0.0000  | 0.0031      | 0.0004          | 0.7847      | 0.9895       |
| `mbert_large_clean_fit_s42`     | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0571        | 0.0571      | 0.0454  | 0.8783      | 0.7813          | 0.0095      | 0.7559       |
| `mbert_large_clean_fit_s42`     | ss_wcp_full           | 1     | cefr_C_edited | 0.0571        | 0.0571      | 0.0454  | 0.8783      | 0.7813          | 0.0095      | 0.7559       |
| `mbert_large_para_aug_s1337`    | global_split          | 1     | ellipse_ell   | 0.9310        | 0.5310      | 0.0085  | 0.0713      | 0.0354          | 0.7481      | 0.9816       |
| `mbert_large_para_aug_s1337`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7039        | 0.5039      | 0.1446  | 0.3586      | 0.3494          | 0.4533      | 0.9194       |
| `mbert_large_para_aug_s1337`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9310        | 0.5310      | 0.0085  | 0.0713      | 0.0354          | 0.7481      | 0.9816       |
| `mbert_large_para_aug_s1337`    | ps_wcp_h3b            | 1     | cefr_C_edited | 0.1558        | 0.1558      | 0.1153  | 0.8893      | 0.7678          | 0.0330      | 0.9154       |
| `mbert_large_para_aug_s1337`    | ss_wcp_full           | 1     | cefr_C_edited | 0.1558        | 0.1558      | 0.1153  | 0.8893      | 0.7678          | 0.0330      | 0.9154       |
| `mbert_large_para_aug_s2026`    | global_split          | 1     | ellipse_ell   | 0.7393        | 0.5277      | 0.0000  | 0.1467      | 0.0993          | 0.6538      | 0.9751       |
| `mbert_large_para_aug_s2026`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6117        | 0.4917      | 0.1262  | 0.3966      | 0.3921          | 0.3923      | 0.9221       |
| `mbert_large_para_aug_s2026`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.7393        | 0.5277      | 0.0000  | 0.1467      | 0.0993          | 0.6538      | 0.9751       |
| `mbert_large_para_aug_s2026`    | ps_wcp_h3b            | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1327  | 0.8444      | 0.7563          | 0.0324      | 0.9386       |
| `mbert_large_para_aug_s2026`    | ss_wcp_full           | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1327  | 0.8444      | 0.7563          | 0.0324      | 0.9386       |
| `mbert_large_para_aug_s42`      | global_split          | 1     | ellipse_ell   | 0.9139        | 0.5334      | 0.0000  | 0.0657      | 0.0286          | 0.7549      | 0.9880       |
| `mbert_large_para_aug_s42`      | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7104        | 0.4904      | 0.1486  | 0.3344      | 0.3393          | 0.4555      | 0.9335       |
| `mbert_large_para_aug_s42`      | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9139        | 0.5334      | 0.0000  | 0.0657      | 0.0286          | 0.7549      | 0.9880       |
| `mbert_large_para_aug_s42`      | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0987        | 0.0987      | 0.0512  | 0.8737      | 0.7660          | 0.0385      | 0.9254       |
| `mbert_large_para_aug_s42`      | ss_wcp_full           | 1     | cefr_C_edited | 0.0987        | 0.0987      | 0.0512  | 0.8737      | 0.7660          | 0.0385      | 0.9254       |
| `zs_surprisal`                  | global_split          | 1     | cefr_A_edited | 0.0671        | 0.0671      | 0.0656  | 0.9905      | 0.9944          | 0.0036      | 0.5119       |
| `zs_surprisal`                  | length_mcp_2505_05084 | len   | cefr_C_edited | 0.0143        | 0.0143      | 0.0113  | 0.9947      | 0.9913          | 0.0046      | 0.4790       |
| `zs_surprisal`                  | ss_mcp_h3a            | 1     | cefr_A_edited | 0.0671        | 0.0671      | 0.0656  | 0.9905      | 0.9944          | 0.0036      | 0.5119       |
| `zs_surprisal`                  | ps_wcp_h3b            | 1     | cefr_A_edited | 0.1070        | 0.1070      | 0.1012  | 0.9793      | 0.9863          | 0.0119      | 0.5903       |
| `zs_surprisal`                  | ss_wcp_full           | 1     | cefr_A_edited | 0.1070        | 0.1070      | 0.1012  | 0.9793      | 0.9863          | 0.0119      | 0.5903       |

![Figure 1: Native vs. Raw ESL vs. Human-Edited ESL FPR Disparity Across Detectors and Conformal Defenses](../../results/phase2/figures/fig1_esl_fpr_disparity.png)

---

## 5. Pillar 3 (H3b): Composed `SS-WCP` Across Mixed Contamination Streams

- **Gate `P2-F5` (H3b `PS-WCP` / Composed `SS-WCP` Shift Coverage):** status `fail` (`p_raw=0.0010`, `p_holm=0.0050`, reason: `ps_wcp_below_pass_threshold`).
- **Primary Run (`mbert_large_clean_fit_s42`) Headlines ($\alpha = 0.10$, target coverage band $[0.87, 0.95]$):**
  - Composed `ss_wcp_full` marginal coverage: 100% pure `0.5939`, 30%-mixed `0.8025`, 10%-mixed `0.8696`.
  - Minimum Kish effective sample size ratio $n_{\text{eff}}/n_{\text{conf}}$ across all three streams: `0.1449`; empirical weight-deviation diagnostic on 100% pure stream (`0.5 * mean(|w_norm * n - 1|)` on `calib_conf` weights, stored under `tv_bound` and inspired by Barber et al., `arXiv:2202.13415`; not a formal population TV coverage bound and `0.0000` for unweighted variants): `0.6115`.
  - Selective risk AURC (100% pure stream): `ss_wcp_full=0.1901` vs. Mahalanobis OOD gate `0.2337` (relative AURC reduction: `0.1864`; both score shared D-QATS probabilities `p_for_h3` at Global T-scaling's `tau_cal` rather than D-QATS's own 1%-FPR threshold `tau_dq` — the same mismatch applies to `ss_wcp` and `mahalanobis_ood` curves in `defense_pareto`, whereas `defense_pareto`'s standalone `dqats` curve uses `tau_dq` — so H3b and `defense_pareto` AURC values compare selective-confidence ranking only under that archived threshold rule, with `ss_wcp_full` identical to `ps_wcp_h3b` under `K = 1`; gate `P2-F5` p-value tests this `rate_100pct` AURC difference only). In the archived primary run, Global Split, SS-MCP and PS-WCP tie SS-WCP exactly on this stream. The gain over Mahalanobis is shared by all four. Their abstentions on the primary run are empty sets across the three streams. See the [archive audit](ARCHIVE_AUDIT.md) for the decomposition and the overlap between the velocity pilot and evaluation samples.

| Run ID                          | Stream      | Variant               | Coverage | Abstain | Set Size | n_eff/n | Weight TV Diag | Unbounded | AURC   | Mahal AURC | Rel AURC Gain |
| ------------------------------- | ----------- | --------------------- | -------- | ------- | -------- | ------- | -------------- | --------- | ------ | ---------- | ------------- |
| `deberta_large_clean_fit_s1337` | rate_100pct | global_split          | 0.5529   | 0.0564  | 0.9436   | 1.0000  | 0.0000         | 0.0000    | 0.4785 | 0.5026     | 0.0481        |
| `deberta_large_clean_fit_s1337` | rate_100pct | length_mcp_2505_05084 | 0.5629   | 0.0532  | 0.9639   | 1.0000  | 0.0000         | 0.0000    | 0.4784 | 0.5026     | 0.0482        |
| `deberta_large_clean_fit_s1337` | rate_100pct | ss_mcp_h3a            | 0.5529   | 0.0564  | 0.9436   | 1.0000  | 0.0000         | 0.0000    | 0.4785 | 0.5026     | 0.0481        |
| `deberta_large_clean_fit_s1337` | rate_100pct | ps_wcp_h3b            | 0.6214   | 0.0789  | 1.0789   | 0.1538  | 0.6000         | 0.0000    | 0.4785 | 0.5026     | 0.0481        |
| `deberta_large_clean_fit_s1337` | rate_100pct | ss_wcp_full           | 0.6214   | 0.0789  | 1.0789   | 0.1538  | 0.6000         | 0.0000    | 0.4785 | 0.5026     | 0.0481        |
| `deberta_large_clean_fit_s1337` | rate_30pct  | global_split          | 0.7951   | 0.0469  | 0.9531   | 1.0000  | 0.0000         | 0.0000    | 0.3177 | 0.4344     | 0.2687        |
| `deberta_large_clean_fit_s1337` | rate_30pct  | length_mcp_2505_05084 | 0.8023   | 0.0566  | 0.9724   | 1.0000  | 0.0000         | 0.0038    | 0.3175 | 0.4344     | 0.2692        |
| `deberta_large_clean_fit_s1337` | rate_30pct  | ss_mcp_h3a            | 0.7951   | 0.0469  | 0.9531   | 1.0000  | 0.0000         | 0.0000    | 0.3177 | 0.4344     | 0.2687        |
| `deberta_large_clean_fit_s1337` | rate_30pct  | ps_wcp_h3b            | 0.8080   | 0.0230  | 0.9770   | 0.8101  | 0.1717         | 0.0000    | 0.3177 | 0.4344     | 0.2687        |
| `deberta_large_clean_fit_s1337` | rate_30pct  | ss_wcp_full           | 0.8080   | 0.0230  | 0.9770   | 0.8101  | 0.1717         | 0.0000    | 0.3177 | 0.4344     | 0.2687        |
| `deberta_large_clean_fit_s1337` | rate_10pct  | global_split          | 0.8669   | 0.0417  | 0.9583   | 1.0000  | 0.0000         | 0.0000    | 0.2836 | 0.4209     | 0.3264        |
| `deberta_large_clean_fit_s1337` | rate_10pct  | length_mcp_2505_05084 | 0.8724   | 0.0555  | 0.9756   | 1.0000  | 0.0000         | 0.0042    | 0.2834 | 0.4209     | 0.3267        |
| `deberta_large_clean_fit_s1337` | rate_10pct  | ss_mcp_h3a            | 0.8669   | 0.0417  | 0.9583   | 1.0000  | 0.0000         | 0.0000    | 0.2836 | 0.4209     | 0.3264        |
| `deberta_large_clean_fit_s1337` | rate_10pct  | ps_wcp_h3b            | 0.8698   | 0.0359  | 0.9641   | 0.9372  | 0.0984         | 0.0000    | 0.2836 | 0.4209     | 0.3264        |
| `deberta_large_clean_fit_s1337` | rate_10pct  | ss_wcp_full           | 0.8698   | 0.0359  | 0.9641   | 0.9372  | 0.0984         | 0.0000    | 0.2836 | 0.4209     | 0.3264        |
| `deberta_large_clean_fit_s2026` | rate_100pct | global_split          | 0.5421   | 0.0596  | 0.9404   | 1.0000  | 0.0000         | 0.0000    | 0.4475 | 0.3762     | -0.1894       |
| `deberta_large_clean_fit_s2026` | rate_100pct | length_mcp_2505_05084 | 0.5450   | 0.0521  | 0.9550   | 1.0000  | 0.0000         | 0.0000    | 0.4473 | 0.3762     | -0.1888       |
| `deberta_large_clean_fit_s2026` | rate_100pct | ss_mcp_h3a            | 0.5421   | 0.0596  | 0.9404   | 1.0000  | 0.0000         | 0.0000    | 0.4475 | 0.3762     | -0.1894       |
| `deberta_large_clean_fit_s2026` | rate_100pct | ps_wcp_h3b            | 0.5804   | 0.0189  | 1.0189   | 0.1495  | 0.6091         | 0.0000    | 0.4475 | 0.3762     | -0.1894       |
| `deberta_large_clean_fit_s2026` | rate_100pct | ss_wcp_full           | 0.5804   | 0.0189  | 1.0189   | 0.1495  | 0.6091         | 0.0000    | 0.4475 | 0.3762     | -0.1894       |
| `deberta_large_clean_fit_s2026` | rate_30pct  | global_split          | 0.7938   | 0.0500  | 0.9500   | 1.0000  | 0.0000         | 0.0000    | 0.2965 | 0.3430     | 0.1355        |
| `deberta_large_clean_fit_s2026` | rate_30pct  | length_mcp_2505_05084 | 0.7981   | 0.0528  | 0.9690   | 1.0000  | 0.0000         | 0.0038    | 0.2964 | 0.3430     | 0.1359        |
| `deberta_large_clean_fit_s2026` | rate_30pct  | ss_mcp_h3a            | 0.7938   | 0.0500  | 0.9500   | 1.0000  | 0.0000         | 0.0000    | 0.2965 | 0.3430     | 0.1355        |
| `deberta_large_clean_fit_s2026` | rate_30pct  | ps_wcp_h3b            | 0.7989   | 0.0403  | 0.9597   | 0.8046  | 0.1817         | 0.0000    | 0.2965 | 0.3430     | 0.1355        |
| `deberta_large_clean_fit_s2026` | rate_30pct  | ss_wcp_full           | 0.7989   | 0.0403  | 0.9597   | 0.8046  | 0.1817         | 0.0000    | 0.2965 | 0.3430     | 0.1355        |
| `deberta_large_clean_fit_s2026` | rate_10pct  | global_split          | 0.8649   | 0.0477  | 0.9523   | 1.0000  | 0.0000         | 0.0000    | 0.2639 | 0.3383     | 0.2198        |
| `deberta_large_clean_fit_s2026` | rate_10pct  | length_mcp_2505_05084 | 0.8699   | 0.0535  | 0.9710   | 1.0000  | 0.0000         | 0.0042    | 0.2640 | 0.3383     | 0.2196        |
| `deberta_large_clean_fit_s2026` | rate_10pct  | ss_mcp_h3a            | 0.8649   | 0.0477  | 0.9523   | 1.0000  | 0.0000         | 0.0000    | 0.2639 | 0.3383     | 0.2198        |
| `deberta_large_clean_fit_s2026` | rate_10pct  | ps_wcp_h3b            | 0.8667   | 0.0448  | 0.9552   | 0.9216  | 0.1136         | 0.0000    | 0.2639 | 0.3383     | 0.2198        |
| `deberta_large_clean_fit_s2026` | rate_10pct  | ss_wcp_full           | 0.8667   | 0.0448  | 0.9552   | 0.9216  | 0.1136         | 0.0000    | 0.2639 | 0.3383     | 0.2198        |
| `deberta_large_clean_fit_s42`   | rate_100pct | global_split          | 0.5493   | 0.0243  | 1.0243   | 1.0000  | 0.0000         | 0.0000    | 0.3266 | 0.3347     | 0.0243        |
| `deberta_large_clean_fit_s42`   | rate_100pct | length_mcp_2505_05084 | 0.5646   | 0.0682  | 1.0318   | 1.0000  | 0.0000         | 0.0000    | 0.3267 | 0.3347     | 0.0238        |
| `deberta_large_clean_fit_s42`   | rate_100pct | ss_mcp_h3a            | 0.5493   | 0.0243  | 1.0243   | 1.0000  | 0.0000         | 0.0000    | 0.3266 | 0.3347     | 0.0243        |
| `deberta_large_clean_fit_s42`   | rate_100pct | ps_wcp_h3b            | 0.6800   | 0.2075  | 1.2075   | 0.1224  | 0.6367         | 0.0000    | 0.3266 | 0.3347     | 0.0243        |
| `deberta_large_clean_fit_s42`   | rate_100pct | ss_wcp_full           | 0.6800   | 0.2075  | 1.2075   | 0.1224  | 0.6367         | 0.0000    | 0.3266 | 0.3347     | 0.0243        |
| `deberta_large_clean_fit_s42`   | rate_30pct  | global_split          | 0.8002   | 0.0372  | 1.0372   | 1.0000  | 0.0000         | 0.0000    | 0.1835 | 0.1966     | 0.0666        |
| `deberta_large_clean_fit_s42`   | rate_30pct  | length_mcp_2505_05084 | 0.8027   | 0.0999  | 1.0493   | 1.0000  | 0.0000         | 0.0038    | 0.1837 | 0.1966     | 0.0655        |
| `deberta_large_clean_fit_s42`   | rate_30pct  | ss_mcp_h3a            | 0.8002   | 0.0372  | 1.0372   | 1.0000  | 0.0000         | 0.0000    | 0.1835 | 0.1966     | 0.0666        |
| `deberta_large_clean_fit_s42`   | rate_30pct  | ps_wcp_h3b            | 0.8322   | 0.1109  | 1.1109   | 0.7783  | 0.1936         | 0.0000    | 0.1835 | 0.1966     | 0.0666        |
| `deberta_large_clean_fit_s42`   | rate_30pct  | ss_wcp_full           | 0.8322   | 0.1109  | 1.1109   | 0.7783  | 0.1936         | 0.0000    | 0.1835 | 0.1966     | 0.0666        |
| `deberta_large_clean_fit_s42`   | rate_10pct  | global_split          | 0.8705   | 0.0401  | 1.0401   | 1.0000  | 0.0000         | 0.0000    | 0.1560 | 0.1627     | 0.0410        |
| `deberta_large_clean_fit_s42`   | rate_10pct  | length_mcp_2505_05084 | 0.8674   | 0.1088  | 1.0498   | 1.0000  | 0.0000         | 0.0042    | 0.1563 | 0.1627     | 0.0391        |
| `deberta_large_clean_fit_s42`   | rate_10pct  | ss_mcp_h3a            | 0.8705   | 0.0401  | 1.0401   | 1.0000  | 0.0000         | 0.0000    | 0.1560 | 0.1627     | 0.0410        |
| `deberta_large_clean_fit_s42`   | rate_10pct  | ps_wcp_h3b            | 0.8799   | 0.0631  | 1.0631   | 0.9145  | 0.1166         | 0.0000    | 0.1560 | 0.1627     | 0.0410        |
| `deberta_large_clean_fit_s42`   | rate_10pct  | ss_wcp_full           | 0.8799   | 0.0631  | 1.0631   | 0.9145  | 0.1166         | 0.0000    | 0.1560 | 0.1627     | 0.0410        |
| `deberta_large_para_aug_s42`    | rate_100pct | global_split          | 0.6679   | 0.0879  | 0.9121   | 1.0000  | 0.0000         | 0.0000    | 0.1897 | 0.1588     | -0.1951       |
| `deberta_large_para_aug_s42`    | rate_100pct | length_mcp_2505_05084 | 0.6754   | 0.1000  | 0.9329   | 1.0000  | 0.0000         | 0.0000    | 0.1901 | 0.1588     | -0.1975       |
| `deberta_large_para_aug_s42`    | rate_100pct | ss_mcp_h3a            | 0.6679   | 0.0879  | 0.9121   | 1.0000  | 0.0000         | 0.0000    | 0.1897 | 0.1588     | -0.1951       |
| `deberta_large_para_aug_s42`    | rate_100pct | ps_wcp_h3b            | 0.7811   | 0.1418  | 1.1418   | 0.1581  | 0.6071         | 0.0000    | 0.1897 | 0.1588     | -0.1951       |
| `deberta_large_para_aug_s42`    | rate_100pct | ss_wcp_full           | 0.7811   | 0.1418  | 1.1418   | 0.1581  | 0.6071         | 0.0000    | 0.1897 | 0.1588     | -0.1951       |
| `deberta_large_para_aug_s42`    | rate_30pct  | global_split          | 0.8305   | 0.0600  | 0.9400   | 1.0000  | 0.0000         | 0.0000    | 0.0995 | 0.1009     | 0.0134        |
| `deberta_large_para_aug_s42`    | rate_30pct  | length_mcp_2505_05084 | 0.8350   | 0.0733  | 0.9621   | 1.0000  | 0.0000         | 0.0038    | 0.0988 | 0.1009     | 0.0205        |
| `deberta_large_para_aug_s42`    | rate_30pct  | ss_mcp_h3a            | 0.8305   | 0.0600  | 0.9400   | 1.0000  | 0.0000         | 0.0000    | 0.0995 | 0.1009     | 0.0134        |
| `deberta_large_para_aug_s42`    | rate_30pct  | ps_wcp_h3b            | 0.8522   | 0.0235  | 0.9765   | 0.8152  | 0.1782         | 0.0000    | 0.0995 | 0.1009     | 0.0134        |
| `deberta_large_para_aug_s42`    | rate_30pct  | ss_wcp_full           | 0.8522   | 0.0235  | 0.9765   | 0.8152  | 0.1782         | 0.0000    | 0.0995 | 0.1009     | 0.0134        |
| `deberta_large_para_aug_s42`    | rate_10pct  | global_split          | 0.8772   | 0.0526  | 0.9474   | 1.0000  | 0.0000         | 0.0000    | 0.0817 | 0.0877     | 0.0677        |
| `deberta_large_para_aug_s42`    | rate_10pct  | length_mcp_2505_05084 | 0.8800   | 0.0671  | 0.9672   | 1.0000  | 0.0000         | 0.0042    | 0.0810 | 0.0877     | 0.0758        |
| `deberta_large_para_aug_s42`    | rate_10pct  | ss_mcp_h3a            | 0.8772   | 0.0526  | 0.9474   | 1.0000  | 0.0000         | 0.0000    | 0.0817 | 0.0877     | 0.0677        |
| `deberta_large_para_aug_s42`    | rate_10pct  | ps_wcp_h3b            | 0.8881   | 0.0359  | 0.9641   | 0.9216  | 0.1112         | 0.0000    | 0.0817 | 0.0877     | 0.0677        |
| `deberta_large_para_aug_s42`    | rate_10pct  | ss_wcp_full           | 0.8881   | 0.0359  | 0.9641   | 0.9216  | 0.1112         | 0.0000    | 0.0817 | 0.0877     | 0.0677        |
| `ext_desklib`                   | rate_100pct | global_split          | 0.5514   | 0.1568  | 0.8432   | 1.0000  | 0.0000         | 0.0000    | 0.1839 | 0.3203     | 0.4259        |
| `ext_desklib`                   | rate_100pct | length_mcp_2505_05084 | 0.5661   | 0.1371  | 0.8686   | 1.0000  | 0.0000         | 0.0000    | 0.1844 | 0.3203     | 0.4243        |
| `ext_desklib`                   | rate_100pct | ss_mcp_h3a            | 0.5514   | 0.1568  | 0.8432   | 1.0000  | 0.0000         | 0.0000    | 0.1839 | 0.3203     | 0.4259        |
| `ext_desklib`                   | rate_100pct | ps_wcp_h3b            | 0.6282   | 0.0057  | 1.0057   | 0.3299  | 0.4240         | 0.0000    | 0.1839 | 0.3203     | 0.4259        |
| `ext_desklib`                   | rate_100pct | ss_wcp_full           | 0.6282   | 0.0057  | 1.0057   | 0.3299  | 0.4240         | 0.0000    | 0.1839 | 0.3203     | 0.4259        |
| `ext_desklib`                   | rate_30pct  | global_split          | 0.7990   | 0.0917  | 0.9083   | 1.0000  | 0.0000         | 0.0000    | 0.0469 | 0.1325     | 0.6462        |
| `ext_desklib`                   | rate_30pct  | length_mcp_2505_05084 | 0.8076   | 0.0861  | 0.9259   | 1.0000  | 0.0000         | 0.0038    | 0.0471 | 0.1325     | 0.6445        |
| `ext_desklib`                   | rate_30pct  | ss_mcp_h3a            | 0.7990   | 0.0917  | 0.9083   | 1.0000  | 0.0000         | 0.0000    | 0.0469 | 0.1325     | 0.6462        |
| `ext_desklib`                   | rate_30pct  | ps_wcp_h3b            | 0.8240   | 0.0485  | 0.9515   | 0.9077  | 0.1131         | 0.0000    | 0.0469 | 0.1325     | 0.6462        |
| `ext_desklib`                   | rate_30pct  | ss_wcp_full           | 0.8240   | 0.0485  | 0.9515   | 0.9077  | 0.1131         | 0.0000    | 0.0469 | 0.1325     | 0.6462        |
| `ext_desklib`                   | rate_10pct  | global_split          | 0.8674   | 0.0720  | 0.9280   | 1.0000  | 0.0000         | 0.0000    | 0.0231 | 0.0811     | 0.7153        |
| `ext_desklib`                   | rate_10pct  | length_mcp_2505_05084 | 0.8741   | 0.0698  | 0.9432   | 1.0000  | 0.0000         | 0.0042    | 0.0234 | 0.0811     | 0.7119        |
| `ext_desklib`                   | rate_10pct  | ss_mcp_h3a            | 0.8674   | 0.0720  | 0.9280   | 1.0000  | 0.0000         | 0.0000    | 0.0231 | 0.0811     | 0.7153        |
| `ext_desklib`                   | rate_10pct  | ps_wcp_h3b            | 0.8807   | 0.0527  | 0.9473   | 0.9635  | 0.0712         | 0.0000    | 0.0231 | 0.0811     | 0.7153        |
| `ext_desklib`                   | rate_10pct  | ss_wcp_full           | 0.8807   | 0.0527  | 0.9473   | 0.9635  | 0.0712         | 0.0000    | 0.0231 | 0.0811     | 0.7153        |
| `ext_radar`                     | rate_100pct | global_split          | 0.9179   | 0.5000  | 1.5000   | 1.0000  | 0.0000         | 0.0000    | 0.2338 | 0.3500     | 0.3321        |
| `ext_radar`                     | rate_100pct | length_mcp_2505_05084 | 0.8939   | 0.4621  | 1.4486   | 1.0000  | 0.0000         | 0.0000    | 0.2359 | 0.3500     | 0.3260        |
| `ext_radar`                     | rate_100pct | ss_mcp_h3a            | 0.9179   | 0.5000  | 1.5000   | 1.0000  | 0.0000         | 0.0000    | 0.2338 | 0.3500     | 0.3321        |
| `ext_radar`                     | rate_100pct | ps_wcp_h3b            | 0.8821   | 0.3929  | 1.3929   | 0.3172  | 0.4306         | 0.0000    | 0.2338 | 0.3500     | 0.3321        |
| `ext_radar`                     | rate_100pct | ss_wcp_full           | 0.8821   | 0.3929  | 1.3929   | 0.3172  | 0.4306         | 0.0000    | 0.2338 | 0.3500     | 0.3321        |
| `ext_radar`                     | rate_30pct  | global_split          | 0.9103   | 0.4662  | 1.4662   | 1.0000  | 0.0000         | 0.0000    | 0.2367 | 0.3826     | 0.3813        |
| `ext_radar`                     | rate_30pct  | length_mcp_2505_05084 | 0.8971   | 0.4419  | 1.4337   | 1.0000  | 0.0000         | 0.0038    | 0.2379 | 0.3826     | 0.3784        |
| `ext_radar`                     | rate_30pct  | ss_mcp_h3a            | 0.9103   | 0.4662  | 1.4662   | 1.0000  | 0.0000         | 0.0000    | 0.2367 | 0.3826     | 0.3813        |
| `ext_radar`                     | rate_30pct  | ps_wcp_h3b            | 0.8938   | 0.4208  | 1.4208   | 0.9046  | 0.1155         | 0.0000    | 0.2367 | 0.3826     | 0.3813        |
| `ext_radar`                     | rate_30pct  | ss_wcp_full           | 0.8938   | 0.4208  | 1.4208   | 0.9046  | 0.1155         | 0.0000    | 0.2367 | 0.3826     | 0.3813        |
| `ext_radar`                     | rate_10pct  | global_split          | 0.9070   | 0.4569  | 1.4569   | 1.0000  | 0.0000         | 0.0000    | 0.2379 | 0.4003     | 0.4058        |
| `ext_radar`                     | rate_10pct  | length_mcp_2505_05084 | 0.8958   | 0.4343  | 1.4265   | 1.0000  | 0.0000         | 0.0042    | 0.2388 | 0.4003     | 0.4035        |
| `ext_radar`                     | rate_10pct  | ss_mcp_h3a            | 0.9070   | 0.4569  | 1.4569   | 1.0000  | 0.0000         | 0.0000    | 0.2379 | 0.4003     | 0.4058        |
| `ext_radar`                     | rate_10pct  | ps_wcp_h3b            | 0.8939   | 0.4220  | 1.4220   | 0.9640  | 0.0716         | 0.0000    | 0.2379 | 0.4003     | 0.4058        |
| `ext_radar`                     | rate_10pct  | ss_wcp_full           | 0.8939   | 0.4220  | 1.4220   | 0.9640  | 0.0716         | 0.0000    | 0.2379 | 0.4003     | 0.4058        |
| `kev_fitted_clean_fit_s1337`    | rate_100pct | global_split          | 0.4796   | 0.3300  | 0.6700   | 1.0000  | 0.0000         | 0.0000    | 0.2472 | 0.2636     | 0.0623        |
| `kev_fitted_clean_fit_s1337`    | rate_100pct | length_mcp_2505_05084 | 0.4868   | 0.3411  | 0.6789   | 1.0000  | 0.0000         | 0.0000    | 0.2468 | 0.2636     | 0.0639        |
| `kev_fitted_clean_fit_s1337`    | rate_100pct | ss_mcp_h3a            | 0.4796   | 0.3300  | 0.6700   | 1.0000  | 0.0000         | 0.0000    | 0.2472 | 0.2636     | 0.0623        |
| `kev_fitted_clean_fit_s1337`    | rate_100pct | ps_wcp_h3b            | 0.5121   | 0.2814  | 0.7186   | 0.1751  | 0.5742         | 0.0000    | 0.2472 | 0.2636     | 0.0623        |
| `kev_fitted_clean_fit_s1337`    | rate_100pct | ss_wcp_full           | 0.5121   | 0.2814  | 0.7186   | 0.1751  | 0.5742         | 0.0000    | 0.2472 | 0.2636     | 0.0623        |
| `kev_fitted_clean_fit_s1337`    | rate_30pct  | global_split          | 0.7758   | 0.1562  | 0.8438   | 1.0000  | 0.0000         | 0.0000    | 0.0447 | 0.0909     | 0.5079        |
| `kev_fitted_clean_fit_s1337`    | rate_30pct  | length_mcp_2505_05084 | 0.7782   | 0.1676  | 0.8536   | 1.0000  | 0.0000         | 0.0038    | 0.0445 | 0.0909     | 0.5106        |
| `kev_fitted_clean_fit_s1337`    | rate_30pct  | ss_mcp_h3a            | 0.7758   | 0.1562  | 0.8438   | 1.0000  | 0.0000         | 0.0000    | 0.0447 | 0.0909     | 0.5079        |
| `kev_fitted_clean_fit_s1337`    | rate_30pct  | ps_wcp_h3b            | 0.7757   | 0.1564  | 0.8436   | 0.8186  | 0.1827         | 0.0000    | 0.0447 | 0.0909     | 0.5079        |
| `kev_fitted_clean_fit_s1337`    | rate_30pct  | ss_wcp_full           | 0.7757   | 0.1564  | 0.8436   | 0.8186  | 0.1827         | 0.0000    | 0.0447 | 0.0909     | 0.5079        |
| `kev_fitted_clean_fit_s1337`    | rate_10pct  | global_split          | 0.8585   | 0.1088  | 0.8912   | 1.0000  | 0.0000         | 0.0000    | 0.0186 | 0.0388     | 0.5189        |
| `kev_fitted_clean_fit_s1337`    | rate_10pct  | length_mcp_2505_05084 | 0.8593   | 0.1192  | 0.9007   | 1.0000  | 0.0000         | 0.0042    | 0.0185 | 0.0388     | 0.5221        |
| `kev_fitted_clean_fit_s1337`    | rate_10pct  | ss_mcp_h3a            | 0.8585   | 0.1088  | 0.8912   | 1.0000  | 0.0000         | 0.0000    | 0.0186 | 0.0388     | 0.5189        |
| `kev_fitted_clean_fit_s1337`    | rate_10pct  | ps_wcp_h3b            | 0.8515   | 0.1173  | 0.8827   | 0.9263  | 0.1159         | 0.0000    | 0.0186 | 0.0388     | 0.5189        |
| `kev_fitted_clean_fit_s1337`    | rate_10pct  | ss_wcp_full           | 0.8515   | 0.1173  | 0.8827   | 0.9263  | 0.1159         | 0.0000    | 0.0186 | 0.0388     | 0.5189        |
| `kev_fitted_clean_fit_s2026`    | rate_100pct | global_split          | 0.4979   | 0.3479  | 0.6521   | 1.0000  | 0.0000         | 0.0000    | 0.2154 | 0.2360     | 0.0873        |
| `kev_fitted_clean_fit_s2026`    | rate_100pct | length_mcp_2505_05084 | 0.4954   | 0.3486  | 0.6514   | 1.0000  | 0.0000         | 0.0000    | 0.2153 | 0.2360     | 0.0876        |
| `kev_fitted_clean_fit_s2026`    | rate_100pct | ss_mcp_h3a            | 0.4979   | 0.3479  | 0.6521   | 1.0000  | 0.0000         | 0.0000    | 0.2154 | 0.2360     | 0.0873        |
| `kev_fitted_clean_fit_s2026`    | rate_100pct | ps_wcp_h3b            | 0.6611   | 0.1196  | 0.8804   | 0.1566  | 0.5713         | 0.0000    | 0.2154 | 0.2360     | 0.0873        |
| `kev_fitted_clean_fit_s2026`    | rate_100pct | ss_wcp_full           | 0.6611   | 0.1196  | 0.8804   | 0.1566  | 0.5713         | 0.0000    | 0.2154 | 0.2360     | 0.0873        |
| `kev_fitted_clean_fit_s2026`    | rate_30pct  | global_split          | 0.7866   | 0.1604  | 0.8396   | 1.0000  | 0.0000         | 0.0000    | 0.0384 | 0.0746     | 0.4858        |
| `kev_fitted_clean_fit_s2026`    | rate_30pct  | length_mcp_2505_05084 | 0.7836   | 0.1645  | 0.8430   | 1.0000  | 0.0000         | 0.0038    | 0.0385 | 0.0746     | 0.4845        |
| `kev_fitted_clean_fit_s2026`    | rate_30pct  | ss_mcp_h3a            | 0.7866   | 0.1604  | 0.8396   | 1.0000  | 0.0000         | 0.0000    | 0.0384 | 0.0746     | 0.4858        |
| `kev_fitted_clean_fit_s2026`    | rate_30pct  | ps_wcp_h3b            | 0.8184   | 0.1189  | 0.8811   | 0.7642  | 0.1867         | 0.0000    | 0.0384 | 0.0746     | 0.4858        |
| `kev_fitted_clean_fit_s2026`    | rate_30pct  | ss_wcp_full           | 0.8184   | 0.1189  | 0.8811   | 0.7642  | 0.1867         | 0.0000    | 0.0384 | 0.0746     | 0.4858        |
| `kev_fitted_clean_fit_s2026`    | rate_10pct  | global_split          | 0.8657   | 0.1096  | 0.8904   | 1.0000  | 0.0000         | 0.0000    | 0.0153 | 0.0372     | 0.5893        |
| `kev_fitted_clean_fit_s2026`    | rate_10pct  | length_mcp_2505_05084 | 0.8652   | 0.1113  | 0.8971   | 1.0000  | 0.0000         | 0.0042    | 0.0154 | 0.0372     | 0.5864        |
| `kev_fitted_clean_fit_s2026`    | rate_10pct  | ss_mcp_h3a            | 0.8657   | 0.1096  | 0.8904   | 1.0000  | 0.0000         | 0.0000    | 0.0153 | 0.0372     | 0.5893        |
| `kev_fitted_clean_fit_s2026`    | rate_10pct  | ps_wcp_h3b            | 0.8781   | 0.0954  | 0.9046   | 0.9030  | 0.1216         | 0.0000    | 0.0153 | 0.0372     | 0.5893        |
| `kev_fitted_clean_fit_s2026`    | rate_10pct  | ss_wcp_full           | 0.8781   | 0.0954  | 0.9046   | 0.9030  | 0.1216         | 0.0000    | 0.0153 | 0.0372     | 0.5893        |
| `kev_fitted_clean_fit_s42`      | rate_100pct | global_split          | 0.5050   | 0.1971  | 0.8029   | 1.0000  | 0.0000         | 0.0000    | 0.5417 | 0.6053     | 0.1051        |
| `kev_fitted_clean_fit_s42`      | rate_100pct | length_mcp_2505_05084 | 0.4911   | 0.2218  | 0.7818   | 1.0000  | 0.0000         | 0.0000    | 0.5415 | 0.6053     | 0.1055        |
| `kev_fitted_clean_fit_s42`      | rate_100pct | ss_mcp_h3a            | 0.5050   | 0.1971  | 0.8029   | 1.0000  | 0.0000         | 0.0000    | 0.5417 | 0.6053     | 0.1051        |
| `kev_fitted_clean_fit_s42`      | rate_100pct | ps_wcp_h3b            | 0.5307   | 0.1482  | 0.8518   | 0.1650  | 0.5785         | 0.0000    | 0.5417 | 0.6053     | 0.1051        |
| `kev_fitted_clean_fit_s42`      | rate_100pct | ss_wcp_full           | 0.5307   | 0.1482  | 0.8518   | 0.1650  | 0.5785         | 0.0000    | 0.5417 | 0.6053     | 0.1051        |
| `kev_fitted_clean_fit_s42`      | rate_30pct  | global_split          | 0.7927   | 0.1077  | 0.8923   | 1.0000  | 0.0000         | 0.0000    | 0.4322 | 0.6334     | 0.3177        |
| `kev_fitted_clean_fit_s42`      | rate_30pct  | length_mcp_2505_05084 | 0.7903   | 0.1225  | 0.8957   | 1.0000  | 0.0000         | 0.0038    | 0.4320 | 0.6334     | 0.3180        |
| `kev_fitted_clean_fit_s42`      | rate_30pct  | ss_mcp_h3a            | 0.7927   | 0.1077  | 0.8923   | 1.0000  | 0.0000         | 0.0000    | 0.4322 | 0.6334     | 0.3177        |
| `kev_fitted_clean_fit_s42`      | rate_30pct  | ps_wcp_h3b            | 0.7995   | 0.0987  | 0.9013   | 0.7499  | 0.1902         | 0.0000    | 0.4322 | 0.6334     | 0.3177        |
| `kev_fitted_clean_fit_s42`      | rate_30pct  | ss_wcp_full           | 0.7995   | 0.0987  | 0.9013   | 0.7499  | 0.1902         | 0.0000    | 0.4322 | 0.6334     | 0.3177        |
| `kev_fitted_clean_fit_s42`      | rate_10pct  | global_split          | 0.8748   | 0.0830  | 0.9170   | 1.0000  | 0.0000         | 0.0000    | 0.4042 | 0.6439     | 0.3722        |
| `kev_fitted_clean_fit_s42`      | rate_10pct  | length_mcp_2505_05084 | 0.8738   | 0.0962  | 0.9255   | 1.0000  | 0.0000         | 0.0042    | 0.4041 | 0.6439     | 0.3725        |
| `kev_fitted_clean_fit_s42`      | rate_10pct  | ss_mcp_h3a            | 0.8748   | 0.0830  | 0.9170   | 1.0000  | 0.0000         | 0.0000    | 0.4042 | 0.6439     | 0.3722        |
| `kev_fitted_clean_fit_s42`      | rate_10pct  | ps_wcp_h3b            | 0.8726   | 0.0854  | 0.9146   | 0.9127  | 0.1215         | 0.0000    | 0.4042 | 0.6439     | 0.3722        |
| `kev_fitted_clean_fit_s42`      | rate_10pct  | ss_wcp_full           | 0.8726   | 0.0854  | 0.9146   | 0.9127  | 0.1215         | 0.0000    | 0.4042 | 0.6439     | 0.3722        |
| `kev_fitted_para_aug_s1337`     | rate_100pct | global_split          | 0.6482   | 0.2625  | 0.7375   | 1.0000  | 0.0000         | 0.0000    | 0.0980 | 0.1316     | 0.2551        |
| `kev_fitted_para_aug_s1337`     | rate_100pct | length_mcp_2505_05084 | 0.6336   | 0.2836  | 0.7164   | 1.0000  | 0.0000         | 0.0000    | 0.0977 | 0.1316     | 0.2576        |
| `kev_fitted_para_aug_s1337`     | rate_100pct | ss_mcp_h3a            | 0.6482   | 0.2625  | 0.7375   | 1.0000  | 0.0000         | 0.0000    | 0.0980 | 0.1316     | 0.2551        |
| `kev_fitted_para_aug_s1337`     | rate_100pct | ps_wcp_h3b            | 0.7975   | 0.0389  | 0.9611   | 0.1491  | 0.5965         | 0.0000    | 0.0980 | 0.1316     | 0.2551        |
| `kev_fitted_para_aug_s1337`     | rate_100pct | ss_wcp_full           | 0.7975   | 0.0389  | 0.9611   | 0.1491  | 0.5965         | 0.0000    | 0.0980 | 0.1316     | 0.2551        |
| `kev_fitted_para_aug_s1337`     | rate_30pct  | global_split          | 0.8370   | 0.1277  | 0.8723   | 1.0000  | 0.0000         | 0.0000    | 0.0262 | 0.0696     | 0.6227        |
| `kev_fitted_para_aug_s1337`     | rate_30pct  | length_mcp_2505_05084 | 0.8282   | 0.1436  | 0.8659   | 1.0000  | 0.0000         | 0.0038    | 0.0262 | 0.0696     | 0.6230        |
| `kev_fitted_para_aug_s1337`     | rate_30pct  | ss_mcp_h3a            | 0.8370   | 0.1277  | 0.8723   | 1.0000  | 0.0000         | 0.0000    | 0.0262 | 0.0696     | 0.6227        |
| `kev_fitted_para_aug_s1337`     | rate_30pct  | ps_wcp_h3b            | 0.8719   | 0.0808  | 0.9192   | 0.7734  | 0.1908         | 0.0000    | 0.0262 | 0.0696     | 0.6227        |
| `kev_fitted_para_aug_s1337`     | rate_30pct  | ss_wcp_full           | 0.8719   | 0.0808  | 0.9192   | 0.7734  | 0.1908         | 0.0000    | 0.0262 | 0.0696     | 0.6227        |
| `kev_fitted_para_aug_s1337`     | rate_10pct  | global_split          | 0.8938   | 0.0868  | 0.9132   | 1.0000  | 0.0000         | 0.0000    | 0.0155 | 0.0546     | 0.7160        |
| `kev_fitted_para_aug_s1337`     | rate_10pct  | length_mcp_2505_05084 | 0.8859   | 0.1007  | 0.9106   | 1.0000  | 0.0000         | 0.0042    | 0.0155 | 0.0546     | 0.7158        |
| `kev_fitted_para_aug_s1337`     | rate_10pct  | ss_mcp_h3a            | 0.8938   | 0.0868  | 0.9132   | 1.0000  | 0.0000         | 0.0000    | 0.0155 | 0.0546     | 0.7160        |
| `kev_fitted_para_aug_s1337`     | rate_10pct  | ps_wcp_h3b            | 0.9033   | 0.0744  | 0.9256   | 0.9141  | 0.1190         | 0.0000    | 0.0155 | 0.0546     | 0.7160        |
| `kev_fitted_para_aug_s1337`     | rate_10pct  | ss_wcp_full           | 0.9033   | 0.0744  | 0.9256   | 0.9141  | 0.1190         | 0.0000    | 0.0155 | 0.0546     | 0.7160        |
| `kev_fitted_para_aug_s2026`     | rate_100pct | global_split          | 0.5357   | 0.4032  | 0.5968   | 1.0000  | 0.0000         | 0.0000    | 0.0873 | 0.1366     | 0.3611        |
| `kev_fitted_para_aug_s2026`     | rate_100pct | length_mcp_2505_05084 | 0.5589   | 0.3707  | 0.6293   | 1.0000  | 0.0000         | 0.0000    | 0.0879 | 0.1366     | 0.3564        |
| `kev_fitted_para_aug_s2026`     | rate_100pct | ss_mcp_h3a            | 0.5357   | 0.4032  | 0.5968   | 1.0000  | 0.0000         | 0.0000    | 0.0873 | 0.1366     | 0.3611        |
| `kev_fitted_para_aug_s2026`     | rate_100pct | ps_wcp_h3b            | 0.6900   | 0.1746  | 0.8254   | 0.1679  | 0.5688         | 0.0000    | 0.0873 | 0.1366     | 0.3611        |
| `kev_fitted_para_aug_s2026`     | rate_100pct | ss_wcp_full           | 0.6900   | 0.1746  | 0.8254   | 0.1679  | 0.5688         | 0.0000    | 0.0873 | 0.1366     | 0.3611        |
| `kev_fitted_para_aug_s2026`     | rate_30pct  | global_split          | 0.7982   | 0.1767  | 0.8233   | 1.0000  | 0.0000         | 0.0000    | 0.0145 | 0.0549     | 0.7365        |
| `kev_fitted_para_aug_s2026`     | rate_30pct  | length_mcp_2505_05084 | 0.8016   | 0.1738  | 0.8337   | 1.0000  | 0.0000         | 0.0038    | 0.0149 | 0.0549     | 0.7292        |
| `kev_fitted_para_aug_s2026`     | rate_30pct  | ss_mcp_h3a            | 0.7982   | 0.1767  | 0.8233   | 1.0000  | 0.0000         | 0.0000    | 0.0145 | 0.0549     | 0.7365        |
| `kev_fitted_para_aug_s2026`     | rate_30pct  | ps_wcp_h3b            | 0.8285   | 0.1381  | 0.8619   | 0.8252  | 0.1711         | 0.0000    | 0.0145 | 0.0549     | 0.7365        |
| `kev_fitted_para_aug_s2026`     | rate_30pct  | ss_wcp_full           | 0.8285   | 0.1381  | 0.8619   | 0.8252  | 0.1711         | 0.0000    | 0.0145 | 0.0549     | 0.7365        |
| `kev_fitted_para_aug_s2026`     | rate_10pct  | global_split          | 0.8735   | 0.1119  | 0.8881   | 1.0000  | 0.0000         | 0.0000    | 0.0058 | 0.0286     | 0.7973        |
| `kev_fitted_para_aug_s2026`     | rate_10pct  | length_mcp_2505_05084 | 0.8734   | 0.1148  | 0.8936   | 1.0000  | 0.0000         | 0.0042    | 0.0061 | 0.0286     | 0.7887        |
| `kev_fitted_para_aug_s2026`     | rate_10pct  | ss_mcp_h3a            | 0.8735   | 0.1119  | 0.8881   | 1.0000  | 0.0000         | 0.0000    | 0.0058 | 0.0286     | 0.7973        |
| `kev_fitted_para_aug_s2026`     | rate_10pct  | ps_wcp_h3b            | 0.8774   | 0.1075  | 0.8925   | 0.9332  | 0.1056         | 0.0000    | 0.0058 | 0.0286     | 0.7973        |
| `kev_fitted_para_aug_s2026`     | rate_10pct  | ss_wcp_full           | 0.8774   | 0.1075  | 0.8925   | 0.9332  | 0.1056         | 0.0000    | 0.0058 | 0.0286     | 0.7973        |
| `kev_fitted_para_aug_s42`       | rate_100pct | global_split          | 0.4654   | 0.4611  | 0.5389   | 1.0000  | 0.0000         | 0.0000    | 0.1151 | 0.1180     | 0.0246        |
| `kev_fitted_para_aug_s42`       | rate_100pct | length_mcp_2505_05084 | 0.4743   | 0.4525  | 0.5475   | 1.0000  | 0.0000         | 0.0000    | 0.1160 | 0.1180     | 0.0165        |
| `kev_fitted_para_aug_s42`       | rate_100pct | ss_mcp_h3a            | 0.4654   | 0.4611  | 0.5389   | 1.0000  | 0.0000         | 0.0000    | 0.1151 | 0.1180     | 0.0246        |
| `kev_fitted_para_aug_s42`       | rate_100pct | ps_wcp_h3b            | 0.6971   | 0.1529  | 0.8471   | 0.1486  | 0.5830         | 0.0000    | 0.1151 | 0.1180     | 0.0246        |
| `kev_fitted_para_aug_s42`       | rate_100pct | ss_wcp_full           | 0.6971   | 0.1529  | 0.8471   | 0.1486  | 0.5830         | 0.0000    | 0.1151 | 0.1180     | 0.0246        |
| `kev_fitted_para_aug_s42`       | rate_30pct  | global_split          | 0.7840   | 0.1911  | 0.8089   | 1.0000  | 0.0000         | 0.0000    | 0.0180 | 0.0352     | 0.4888        |
| `kev_fitted_para_aug_s42`       | rate_30pct  | length_mcp_2505_05084 | 0.7875   | 0.1909  | 0.8166   | 1.0000  | 0.0000         | 0.0038    | 0.0181 | 0.0352     | 0.4840        |
| `kev_fitted_para_aug_s42`       | rate_30pct  | ss_mcp_h3a            | 0.7840   | 0.1911  | 0.8089   | 1.0000  | 0.0000         | 0.0000    | 0.0180 | 0.0352     | 0.4888        |
| `kev_fitted_para_aug_s42`       | rate_30pct  | ps_wcp_h3b            | 0.8183   | 0.1508  | 0.8492   | 0.7881  | 0.1840         | 0.0000    | 0.0180 | 0.0352     | 0.4888        |
| `kev_fitted_para_aug_s42`       | rate_30pct  | ss_wcp_full           | 0.8183   | 0.1508  | 0.8492   | 0.7881  | 0.1840         | 0.0000    | 0.0180 | 0.0352     | 0.4888        |
| `kev_fitted_para_aug_s42`       | rate_10pct  | global_split          | 0.8719   | 0.1176  | 0.8824   | 1.0000  | 0.0000         | 0.0000    | 0.0060 | 0.0183     | 0.6711        |
| `kev_fitted_para_aug_s42`       | rate_10pct  | length_mcp_2505_05084 | 0.8728   | 0.1203  | 0.8881   | 1.0000  | 0.0000         | 0.0042    | 0.0061 | 0.0183     | 0.6653        |
| `kev_fitted_para_aug_s42`       | rate_10pct  | ss_mcp_h3a            | 0.8719   | 0.1176  | 0.8824   | 1.0000  | 0.0000         | 0.0000    | 0.0060 | 0.0183     | 0.6711        |
| `kev_fitted_para_aug_s42`       | rate_10pct  | ps_wcp_h3b            | 0.8790   | 0.1100  | 0.8900   | 0.9191  | 0.1149         | 0.0000    | 0.0060 | 0.0183     | 0.6711        |
| `kev_fitted_para_aug_s42`       | rate_10pct  | ss_wcp_full           | 0.8790   | 0.1100  | 0.8900   | 0.9191  | 0.1149         | 0.0000    | 0.0060 | 0.0183     | 0.6711        |
| `mbert_large_clean_fit_s1337`   | rate_100pct | global_split          | 0.5289   | 0.3039  | 0.6961   | 1.0000  | 0.0000         | 0.0000    | 0.1754 | 0.2552     | 0.3127        |
| `mbert_large_clean_fit_s1337`   | rate_100pct | length_mcp_2505_05084 | 0.5321   | 0.3021  | 0.6979   | 1.0000  | 0.0000         | 0.0000    | 0.1751 | 0.2552     | 0.3136        |
| `mbert_large_clean_fit_s1337`   | rate_100pct | ss_mcp_h3a            | 0.5289   | 0.3039  | 0.6961   | 1.0000  | 0.0000         | 0.0000    | 0.1754 | 0.2552     | 0.3127        |
| `mbert_large_clean_fit_s1337`   | rate_100pct | ps_wcp_h3b            | 0.6486   | 0.1029  | 0.8971   | 0.1502  | 0.6059         | 0.0000    | 0.1754 | 0.2552     | 0.3127        |
| `mbert_large_clean_fit_s1337`   | rate_100pct | ss_wcp_full           | 0.6486   | 0.1029  | 0.8971   | 0.1502  | 0.6059         | 0.0000    | 0.1754 | 0.2552     | 0.3127        |
| `mbert_large_clean_fit_s1337`   | rate_30pct  | global_split          | 0.7989   | 0.1464  | 0.8536   | 1.0000  | 0.0000         | 0.0000    | 0.0293 | 0.0798     | 0.6334        |
| `mbert_large_clean_fit_s1337`   | rate_30pct  | length_mcp_2505_05084 | 0.7965   | 0.1530  | 0.8545   | 1.0000  | 0.0000         | 0.0038    | 0.0293 | 0.0798     | 0.6328        |
| `mbert_large_clean_fit_s1337`   | rate_30pct  | ss_mcp_h3a            | 0.7989   | 0.1464  | 0.8536   | 1.0000  | 0.0000         | 0.0000    | 0.0293 | 0.0798     | 0.6334        |
| `mbert_large_clean_fit_s1337`   | rate_30pct  | ps_wcp_h3b            | 0.8271   | 0.1106  | 0.8894   | 0.8130  | 0.1766         | 0.0000    | 0.0293 | 0.0798     | 0.6334        |
| `mbert_large_clean_fit_s1337`   | rate_30pct  | ss_wcp_full           | 0.8271   | 0.1106  | 0.8894   | 0.8130  | 0.1766         | 0.0000    | 0.0293 | 0.0798     | 0.6334        |
| `mbert_large_clean_fit_s1337`   | rate_10pct  | global_split          | 0.8760   | 0.1015  | 0.8985   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0315     | 0.6921        |
| `mbert_large_clean_fit_s1337`   | rate_10pct  | length_mcp_2505_05084 | 0.8712   | 0.1112  | 0.8972   | 1.0000  | 0.0000         | 0.0042    | 0.0097 | 0.0315     | 0.6914        |
| `mbert_large_clean_fit_s1337`   | rate_10pct  | ss_mcp_h3a            | 0.8760   | 0.1015  | 0.8985   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0315     | 0.6921        |
| `mbert_large_clean_fit_s1337`   | rate_10pct  | ps_wcp_h3b            | 0.8828   | 0.0942  | 0.9058   | 0.9197  | 0.1131         | 0.0000    | 0.0097 | 0.0315     | 0.6921        |
| `mbert_large_clean_fit_s1337`   | rate_10pct  | ss_wcp_full           | 0.8828   | 0.0942  | 0.9058   | 0.9197  | 0.1131         | 0.0000    | 0.0097 | 0.0315     | 0.6921        |
| `mbert_large_clean_fit_s2026`   | rate_100pct | global_split          | 0.5336   | 0.2964  | 0.7036   | 1.0000  | 0.0000         | 0.0000    | 0.1832 | 0.1855     | 0.0126        |
| `mbert_large_clean_fit_s2026`   | rate_100pct | length_mcp_2505_05084 | 0.5318   | 0.2982  | 0.7018   | 1.0000  | 0.0000         | 0.0000    | 0.1830 | 0.1855     | 0.0138        |
| `mbert_large_clean_fit_s2026`   | rate_100pct | ss_mcp_h3a            | 0.5336   | 0.2964  | 0.7036   | 1.0000  | 0.0000         | 0.0000    | 0.1832 | 0.1855     | 0.0126        |
| `mbert_large_clean_fit_s2026`   | rate_100pct | ps_wcp_h3b            | 0.5950   | 0.1896  | 0.8104   | 0.1388  | 0.6383         | 0.0000    | 0.1832 | 0.1855     | 0.0126        |
| `mbert_large_clean_fit_s2026`   | rate_100pct | ss_wcp_full           | 0.5950   | 0.1896  | 0.8104   | 0.1388  | 0.6383         | 0.0000    | 0.1832 | 0.1855     | 0.0126        |
| `mbert_large_clean_fit_s2026`   | rate_30pct  | global_split          | 0.8031   | 0.1449  | 0.8551   | 1.0000  | 0.0000         | 0.0000    | 0.0317 | 0.0626     | 0.4934        |
| `mbert_large_clean_fit_s2026`   | rate_30pct  | length_mcp_2505_05084 | 0.7981   | 0.1542  | 0.8533   | 1.0000  | 0.0000         | 0.0038    | 0.0314 | 0.0626     | 0.4977        |
| `mbert_large_clean_fit_s2026`   | rate_30pct  | ss_mcp_h3a            | 0.8031   | 0.1449  | 0.8551   | 1.0000  | 0.0000         | 0.0000    | 0.0317 | 0.0626     | 0.4934        |
| `mbert_large_clean_fit_s2026`   | rate_30pct  | ps_wcp_h3b            | 0.8143   | 0.1299  | 0.8701   | 0.8008  | 0.1813         | 0.0000    | 0.0317 | 0.0626     | 0.4934        |
| `mbert_large_clean_fit_s2026`   | rate_30pct  | ss_wcp_full           | 0.8143   | 0.1299  | 0.8701   | 0.8008  | 0.1813         | 0.0000    | 0.0317 | 0.0626     | 0.4934        |
| `mbert_large_clean_fit_s2026`   | rate_10pct  | global_split          | 0.8785   | 0.1034  | 0.8966   | 1.0000  | 0.0000         | 0.0000    | 0.0096 | 0.0262     | 0.6354        |
| `mbert_large_clean_fit_s2026`   | rate_10pct  | length_mcp_2505_05084 | 0.8717   | 0.1151  | 0.8933   | 1.0000  | 0.0000         | 0.0042    | 0.0093 | 0.0262     | 0.6433        |
| `mbert_large_clean_fit_s2026`   | rate_10pct  | ss_mcp_h3a            | 0.8785   | 0.1034  | 0.8966   | 1.0000  | 0.0000         | 0.0000    | 0.0096 | 0.0262     | 0.6354        |
| `mbert_large_clean_fit_s2026`   | rate_10pct  | ps_wcp_h3b            | 0.8791   | 0.1026  | 0.8974   | 0.9186  | 0.1147         | 0.0000    | 0.0096 | 0.0262     | 0.6354        |
| `mbert_large_clean_fit_s2026`   | rate_10pct  | ss_wcp_full           | 0.8791   | 0.1026  | 0.8974   | 0.9186  | 0.1147         | 0.0000    | 0.0096 | 0.0262     | 0.6354        |
| `mbert_large_clean_fit_s42`     | rate_100pct | global_split          | 0.4957   | 0.3125  | 0.6875   | 1.0000  | 0.0000         | 0.0000    | 0.1901 | 0.2337     | 0.1864        |
| `mbert_large_clean_fit_s42`     | rate_100pct | length_mcp_2505_05084 | 0.5050   | 0.3079  | 0.6921   | 1.0000  | 0.0000         | 0.0000    | 0.1897 | 0.2337     | 0.1881        |
| `mbert_large_clean_fit_s42`     | rate_100pct | ss_mcp_h3a            | 0.4957   | 0.3125  | 0.6875   | 1.0000  | 0.0000         | 0.0000    | 0.1901 | 0.2337     | 0.1864        |
| `mbert_large_clean_fit_s42`     | rate_100pct | ps_wcp_h3b            | 0.5939   | 0.1611  | 0.8389   | 0.1449  | 0.6115         | 0.0000    | 0.1901 | 0.2337     | 0.1864        |
| `mbert_large_clean_fit_s42`     | rate_100pct | ss_wcp_full           | 0.5939   | 0.1611  | 0.8389   | 0.1449  | 0.6115         | 0.0000    | 0.1901 | 0.2337     | 0.1864        |
| `mbert_large_clean_fit_s42`     | rate_30pct  | global_split          | 0.7889   | 0.1523  | 0.8477   | 1.0000  | 0.0000         | 0.0000    | 0.0321 | 0.0717     | 0.5523        |
| `mbert_large_clean_fit_s42`     | rate_30pct  | length_mcp_2505_05084 | 0.7895   | 0.1569  | 0.8506   | 1.0000  | 0.0000         | 0.0038    | 0.0320 | 0.0717     | 0.5529        |
| `mbert_large_clean_fit_s42`     | rate_30pct  | ss_mcp_h3a            | 0.7889   | 0.1523  | 0.8477   | 1.0000  | 0.0000         | 0.0000    | 0.0321 | 0.0717     | 0.5523        |
| `mbert_large_clean_fit_s42`     | rate_30pct  | ps_wcp_h3b            | 0.8025   | 0.1368  | 0.8632   | 0.8197  | 0.1812         | 0.0000    | 0.0321 | 0.0717     | 0.5523        |
| `mbert_large_clean_fit_s42`     | rate_30pct  | ss_wcp_full           | 0.8025   | 0.1368  | 0.8632   | 0.8197  | 0.1812         | 0.0000    | 0.0321 | 0.0717     | 0.5523        |
| `mbert_large_clean_fit_s42`     | rate_10pct  | global_split          | 0.8701   | 0.1088  | 0.8912   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0258     | 0.6220        |
| `mbert_large_clean_fit_s42`     | rate_10pct  | length_mcp_2505_05084 | 0.8678   | 0.1157  | 0.8927   | 1.0000  | 0.0000         | 0.0042    | 0.0097 | 0.0258     | 0.6229        |
| `mbert_large_clean_fit_s42`     | rate_10pct  | ss_mcp_h3a            | 0.8701   | 0.1088  | 0.8912   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0258     | 0.6220        |
| `mbert_large_clean_fit_s42`     | rate_10pct  | ps_wcp_h3b            | 0.8696   | 0.1092  | 0.8908   | 0.9241  | 0.1132         | 0.0000    | 0.0097 | 0.0258     | 0.6220        |
| `mbert_large_clean_fit_s42`     | rate_10pct  | ss_wcp_full           | 0.8696   | 0.1092  | 0.8908   | 0.9241  | 0.1132         | 0.0000    | 0.0097 | 0.0258     | 0.6220        |
| `mbert_large_para_aug_s1337`    | rate_100pct | global_split          | 0.4768   | 0.4975  | 0.5025   | 1.0000  | 0.0000         | 0.0000    | 0.0623 | 0.1193     | 0.4776        |
| `mbert_large_para_aug_s1337`    | rate_100pct | length_mcp_2505_05084 | 0.4925   | 0.4793  | 0.5207   | 1.0000  | 0.0000         | 0.0000    | 0.0626 | 0.1193     | 0.4756        |
| `mbert_large_para_aug_s1337`    | rate_100pct | ss_mcp_h3a            | 0.4768   | 0.4975  | 0.5025   | 1.0000  | 0.0000         | 0.0000    | 0.0623 | 0.1193     | 0.4776        |
| `mbert_large_para_aug_s1337`    | rate_100pct | ps_wcp_h3b            | 0.7129   | 0.2150  | 0.7850   | 0.1167  | 0.6420         | 0.0000    | 0.0623 | 0.1193     | 0.4776        |
| `mbert_large_para_aug_s1337`    | rate_100pct | ss_wcp_full           | 0.7129   | 0.2150  | 0.7850   | 0.1167  | 0.6420         | 0.0000    | 0.0623 | 0.1193     | 0.4776        |
| `mbert_large_para_aug_s1337`    | rate_30pct  | global_split          | 0.7791   | 0.2117  | 0.7883   | 1.0000  | 0.0000         | 0.0000    | 0.0082 | 0.0374     | 0.7808        |
| `mbert_large_para_aug_s1337`    | rate_30pct  | length_mcp_2505_05084 | 0.7829   | 0.2112  | 0.7963   | 1.0000  | 0.0000         | 0.0038    | 0.0082 | 0.0374     | 0.7809        |
| `mbert_large_para_aug_s1337`    | rate_30pct  | ss_mcp_h3a            | 0.7791   | 0.2117  | 0.7883   | 1.0000  | 0.0000         | 0.0000    | 0.0082 | 0.0374     | 0.7808        |
| `mbert_large_para_aug_s1337`    | rate_30pct  | ps_wcp_h3b            | 0.8079   | 0.1803  | 0.8197   | 0.7931  | 0.1886         | 0.0000    | 0.0082 | 0.0374     | 0.7808        |
| `mbert_large_para_aug_s1337`    | rate_30pct  | ss_wcp_full           | 0.8079   | 0.1803  | 0.8197   | 0.7931  | 0.1886         | 0.0000    | 0.0082 | 0.0374     | 0.7808        |
| `mbert_large_para_aug_s1337`    | rate_10pct  | global_split          | 0.8631   | 0.1324  | 0.8676   | 1.0000  | 0.0000         | 0.0000    | 0.0026 | 0.0176     | 0.8540        |
| `mbert_large_para_aug_s1337`    | rate_10pct  | length_mcp_2505_05084 | 0.8655   | 0.1339  | 0.8745   | 1.0000  | 0.0000         | 0.0042    | 0.0026 | 0.0176     | 0.8539        |
| `mbert_large_para_aug_s1337`    | rate_10pct  | ss_mcp_h3a            | 0.8631   | 0.1324  | 0.8676   | 1.0000  | 0.0000         | 0.0000    | 0.0026 | 0.0176     | 0.8540        |
| `mbert_large_para_aug_s1337`    | rate_10pct  | ps_wcp_h3b            | 0.8650   | 0.1305  | 0.8695   | 0.9160  | 0.1163         | 0.0000    | 0.0026 | 0.0176     | 0.8540        |
| `mbert_large_para_aug_s1337`    | rate_10pct  | ss_wcp_full           | 0.8650   | 0.1305  | 0.8695   | 0.9160  | 0.1163         | 0.0000    | 0.0026 | 0.0176     | 0.8540        |
| `mbert_large_para_aug_s2026`    | rate_100pct | global_split          | 0.4564   | 0.5079  | 0.4921   | 1.0000  | 0.0000         | 0.0000    | 0.0730 | 0.1310     | 0.4425        |
| `mbert_large_para_aug_s2026`    | rate_100pct | length_mcp_2505_05084 | 0.4707   | 0.4946  | 0.5054   | 1.0000  | 0.0000         | 0.0000    | 0.0728 | 0.1310     | 0.4443        |
| `mbert_large_para_aug_s2026`    | rate_100pct | ss_mcp_h3a            | 0.4564   | 0.5079  | 0.4921   | 1.0000  | 0.0000         | 0.0000    | 0.0730 | 0.1310     | 0.4425        |
| `mbert_large_para_aug_s2026`    | rate_100pct | ps_wcp_h3b            | 0.6336   | 0.2875  | 0.7125   | 0.1125  | 0.6360         | 0.0000    | 0.0730 | 0.1310     | 0.4425        |
| `mbert_large_para_aug_s2026`    | rate_100pct | ss_wcp_full           | 0.6336   | 0.2875  | 0.7125   | 0.1125  | 0.6360         | 0.0000    | 0.0730 | 0.1310     | 0.4425        |
| `mbert_large_para_aug_s2026`    | rate_30pct  | global_split          | 0.7721   | 0.2161  | 0.7839   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0432     | 0.7758        |
| `mbert_large_para_aug_s2026`    | rate_30pct  | length_mcp_2505_05084 | 0.7780   | 0.2144  | 0.7931   | 1.0000  | 0.0000         | 0.0038    | 0.0097 | 0.0432     | 0.7767        |
| `mbert_large_para_aug_s2026`    | rate_30pct  | ss_mcp_h3a            | 0.7721   | 0.2161  | 0.7839   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0432     | 0.7758        |
| `mbert_large_para_aug_s2026`    | rate_30pct  | ps_wcp_h3b            | 0.8112   | 0.1724  | 0.8276   | 0.7665  | 0.1981         | 0.0000    | 0.0097 | 0.0432     | 0.7758        |
| `mbert_large_para_aug_s2026`    | rate_30pct  | ss_wcp_full           | 0.8112   | 0.1724  | 0.8276   | 0.7665  | 0.1981         | 0.0000    | 0.0097 | 0.0432     | 0.7758        |
| `mbert_large_para_aug_s2026`    | rate_10pct  | global_split          | 0.8592   | 0.1357  | 0.8643   | 1.0000  | 0.0000         | 0.0000    | 0.0028 | 0.0214     | 0.8699        |
| `mbert_large_para_aug_s2026`    | rate_10pct  | length_mcp_2505_05084 | 0.8626   | 0.1367  | 0.8717   | 1.0000  | 0.0000         | 0.0042    | 0.0028 | 0.0214     | 0.8698        |
| `mbert_large_para_aug_s2026`    | rate_10pct  | ss_mcp_h3a            | 0.8592   | 0.1357  | 0.8643   | 1.0000  | 0.0000         | 0.0000    | 0.0028 | 0.0214     | 0.8699        |
| `mbert_large_para_aug_s2026`    | rate_10pct  | ps_wcp_h3b            | 0.8679   | 0.1265  | 0.8735   | 0.8992  | 0.1261         | 0.0000    | 0.0028 | 0.0214     | 0.8699        |
| `mbert_large_para_aug_s2026`    | rate_10pct  | ss_wcp_full           | 0.8679   | 0.1265  | 0.8735   | 0.8992  | 0.1261         | 0.0000    | 0.0028 | 0.0214     | 0.8699        |
| `mbert_large_para_aug_s42`      | rate_100pct | global_split          | 0.4371   | 0.5261  | 0.4739   | 1.0000  | 0.0000         | 0.0000    | 0.0807 | 0.1357     | 0.4057        |
| `mbert_large_para_aug_s42`      | rate_100pct | length_mcp_2505_05084 | 0.4550   | 0.5118  | 0.4882   | 1.0000  | 0.0000         | 0.0000    | 0.0793 | 0.1357     | 0.4157        |
| `mbert_large_para_aug_s42`      | rate_100pct | ss_mcp_h3a            | 0.4371   | 0.5261  | 0.4739   | 1.0000  | 0.0000         | 0.0000    | 0.0807 | 0.1357     | 0.4057        |
| `mbert_large_para_aug_s42`      | rate_100pct | ps_wcp_h3b            | 0.6246   | 0.2936  | 0.7064   | 0.1139  | 0.6409         | 0.0000    | 0.0807 | 0.1357     | 0.4057        |
| `mbert_large_para_aug_s42`      | rate_100pct | ss_wcp_full           | 0.6246   | 0.2936  | 0.7064   | 0.1139  | 0.6409         | 0.0000    | 0.0807 | 0.1357     | 0.4057        |
| `mbert_large_para_aug_s42`      | rate_30pct  | global_split          | 0.7692   | 0.2191  | 0.7809   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0357     | 0.7268        |
| `mbert_large_para_aug_s42`      | rate_30pct  | length_mcp_2505_05084 | 0.7748   | 0.2185  | 0.7890   | 1.0000  | 0.0000         | 0.0038    | 0.0096 | 0.0357     | 0.7321        |
| `mbert_large_para_aug_s42`      | rate_30pct  | ss_mcp_h3a            | 0.7692   | 0.2191  | 0.7809   | 1.0000  | 0.0000         | 0.0000    | 0.0097 | 0.0357     | 0.7268        |
| `mbert_large_para_aug_s42`      | rate_30pct  | ps_wcp_h3b            | 0.7970   | 0.1886  | 0.8114   | 0.7621  | 0.2049         | 0.0000    | 0.0097 | 0.0357     | 0.7268        |
| `mbert_large_para_aug_s42`      | rate_30pct  | ss_wcp_full           | 0.7970   | 0.1886  | 0.8114   | 0.7621  | 0.2049         | 0.0000    | 0.0097 | 0.0357     | 0.7268        |
| `mbert_large_para_aug_s42`      | rate_10pct  | global_split          | 0.8649   | 0.1306  | 0.8694   | 1.0000  | 0.0000         | 0.0000    | 0.0024 | 0.0144     | 0.8313        |
| `mbert_large_para_aug_s42`      | rate_10pct  | length_mcp_2505_05084 | 0.8658   | 0.1343  | 0.8741   | 1.0000  | 0.0000         | 0.0042    | 0.0023 | 0.0144     | 0.8365        |
| `mbert_large_para_aug_s42`      | rate_10pct  | ss_mcp_h3a            | 0.8649   | 0.1306  | 0.8694   | 1.0000  | 0.0000         | 0.0000    | 0.0024 | 0.0144     | 0.8313        |
| `mbert_large_para_aug_s42`      | rate_10pct  | ps_wcp_h3b            | 0.8685   | 0.1267  | 0.8733   | 0.8970  | 0.1328         | 0.0000    | 0.0024 | 0.0144     | 0.8313        |
| `mbert_large_para_aug_s42`      | rate_10pct  | ss_wcp_full           | 0.8685   | 0.1267  | 0.8733   | 0.8970  | 0.1328         | 0.0000    | 0.0024 | 0.0144     | 0.8313        |
| `zs_surprisal`                  | rate_100pct | global_split          | 0.8375   | 0.5161  | 1.5161   | 1.0000  | 0.0000         | 0.0000    | 0.3578 | 0.3409     | -0.0495       |
| `zs_surprisal`                  | rate_100pct | length_mcp_2505_05084 | 0.8386   | 0.5089  | 1.5068   | 1.0000  | 0.0000         | 0.0000    | 0.3564 | 0.3409     | -0.0453       |
| `zs_surprisal`                  | rate_100pct | ss_mcp_h3a            | 0.8375   | 0.5161  | 1.5161   | 1.0000  | 0.0000         | 0.0000    | 0.3578 | 0.3409     | -0.0495       |
| `zs_surprisal`                  | rate_100pct | ps_wcp_h3b            | 0.8804   | 0.6368  | 1.6368   | 0.3369  | 0.4308         | 0.0000    | 0.3578 | 0.3409     | -0.0495       |
| `zs_surprisal`                  | rate_100pct | ss_wcp_full           | 0.8804   | 0.6368  | 1.6368   | 0.3369  | 0.4308         | 0.0000    | 0.3578 | 0.3409     | -0.0495       |
| `zs_surprisal`                  | rate_30pct  | global_split          | 0.8745   | 0.4832  | 1.4832   | 1.0000  | 0.0000         | 0.0000    | 0.2426 | 0.2938     | 0.1744        |
| `zs_surprisal`                  | rate_30pct  | length_mcp_2505_05084 | 0.8761   | 0.4867  | 1.4837   | 1.0000  | 0.0000         | 0.0038    | 0.2425 | 0.2938     | 0.1745        |
| `zs_surprisal`                  | rate_30pct  | ss_mcp_h3a            | 0.8745   | 0.4832  | 1.4832   | 1.0000  | 0.0000         | 0.0000    | 0.2426 | 0.2938     | 0.1744        |
| `zs_surprisal`                  | rate_30pct  | ps_wcp_h3b            | 0.8781   | 0.4941  | 1.4941   | 0.9109  | 0.1117         | 0.0000    | 0.2426 | 0.2938     | 0.1744        |
| `zs_surprisal`                  | rate_30pct  | ss_wcp_full           | 0.8781   | 0.4941  | 1.4941   | 0.9109  | 0.1117         | 0.0000    | 0.2426 | 0.2938     | 0.1744        |
| `zs_surprisal`                  | rate_10pct  | global_split          | 0.8864   | 0.4726  | 1.4726   | 1.0000  | 0.0000         | 0.0000    | 0.2129 | 0.2782     | 0.2347        |
| `zs_surprisal`                  | rate_10pct  | length_mcp_2505_05084 | 0.8881   | 0.4777  | 1.4749   | 1.0000  | 0.0000         | 0.0042    | 0.2130 | 0.2782     | 0.2342        |
| `zs_surprisal`                  | rate_10pct  | ss_mcp_h3a            | 0.8864   | 0.4726  | 1.4726   | 1.0000  | 0.0000         | 0.0000    | 0.2129 | 0.2782     | 0.2347        |
| `zs_surprisal`                  | rate_10pct  | ps_wcp_h3b            | 0.8843   | 0.4678  | 1.4678   | 0.9600  | 0.0732         | 0.0000    | 0.2129 | 0.2782     | 0.2347        |
| `zs_surprisal`                  | rate_10pct  | ss_wcp_full           | 0.8843   | 0.4678  | 1.4678   | 0.9600  | 0.0732         | 0.0000    | 0.2129 | 0.2782     | 0.2347        |

![Figure 3: Selective-Classification AURC / Risk-Coverage and Defense Pareto Frontier Across Defenses](../../results/phase2/figures/fig3_defense_pareto.png)

---

## 6. Pillar 4 (H4): Early-Kill Gated Manifold Contraction Velocity

- **Gate `P2-F6` (H4 Manifold Contraction Velocity Booster):** status `kill` (`p_raw=0.0010`, `p_holm=0.0050`, reason: `latency_unjustified_kill`).
- **Execution Status:** `available=true`, `pilot_verdict=PILOT_PASS` — Calibrated on source_id-disjoint calib_vel (n=2000) -> eval_vel (n=6000); Burst-1 1,000-doc pilot overlaps eval_vel.
- **Pilot & Full Metrics:** Burst-1 pilot `AUROC=0.9281` (1,000-doc pilot contrasting `eval_esl` human essays against a RAID AI pool of clean and paraphrase rows sampled from `eval_vel`, confounding domain with class and overlapping the 6,000-doc `eval_vel` evaluation split, even though `calib_vel` is `source_id`-disjoint from `eval_vel`); in Stage W7, velocity-augmented D-QATS fits with `dose_targets=None` (unsupervised standardized RMS magnitude of `[v, s2, dppl]`, not a supervised dose regressor) and sets both 1%-FPR thresholds (`tau_base`, `tau_vel`) in-sample on `calib_vel`. On `eval_vel`, ESL FPR baseline `0.7953` vs. velocity-augmented `0.8013` (relative reduction `-0.0075`); single-pass RAID paraphrase `ECE_db` (stored in JSON under legacy `rel_k2_ece_reduction`/`abs_k2_ece_gain` keys) baseline `0.2305` vs. velocity-augmented `0.2374` (`vel - base = +0.0069`, relative reduction `-0.0301`, absolute gain `-0.0069`; `P2-F6` two-sided p-value tests this single-pass RAID paraphrase `ECE_db` difference, so rejection on the archived run reflects an adverse worsening rather than a gain).

| Available | Pilot Verdict | Pilot AUROC | ESL FPR Base | ESL FPR Vel | Rel ESL Cut | Para ECE Base | Para ECE Vel | Rel 1-Pass RAID ECE Cut | Abs 1-Pass RAID ECE Gain |
| --------- | ------------- | ----------- | ------------ | ----------- | ----------- | ------------- | ------------ | ----------------------- | ------------------------ |
| true      | PILOT_PASS    | 0.9281      | 0.7953       | 0.8013      | -0.0075     | 0.2305        | 0.2374       | -0.0301                 | -0.0069                  |

![Figure 4: Authentic kev_fitted vs. Encoders, H4 Velocity Gate, and Dual Raw/NFKC Unicode Audit Diagnostics](../../results/phase2/figures/fig4_kev_and_h4_diagnostics.png)

---

## 7. Engineering Gate (`P2-F7`) & Automated Verification

- **Gate `P2-F7` (Engineering & Phase 1 Preservation):** status `fail` (reason: `engineering_check_failed`).
  - **Archived Passing Sub-Checks & Retrospective `pytest` Receipt:** pure-NumPy core AST check (`pure_numpy_core=true`), frozen Phase 1 preservation (`phase1_frozen_clean=true`), and `pytest_passed=true`. The archived `pytest` receipt (`rc=0`) was added retrospectively in commit `0bbd5da` without an archived test log and is distinct from running `pytest` directly on the current checkout (a fresh CLI `w7_run_analysis.py` rerun fails closed with `pytest` unverified).
  - **Failing sub-check (storage hygiene):** `storage_hygiene_ok=false`. At the archived checkpoint, tracked files under `results/phase2/` totaled `329.65` MB across `50` files (the 23 `.npz` prediction archives alone total `320.3` MB), exceeding the recorded `50` MB limit. The original implementation assumed both storage and test success; the corrected gate requires measured evidence for each condition.
- **Current distribution.** The prediction files remain in Git history at `7b6f02e`. In a full clone, run `python3 experiments/phase2/restore_predictions.py` before the archive audit or a fresh analysis. The script verifies all 23 SHA-256 digests. The smaller current tree leaves the historical decision unchanged.
- **Deterministic Re-Render & Strict Number Audit:**

```bash
python3 experiments/phase2/render_paper_p2.py \
  --summary results/phase2/summary_p2.json \
  --out-dir docs/phase2

python3 experiments/phase2/verify_paper_numbers.py \
  --summary results/phase2/summary_p2.json \
  --docs docs/phase2/RESULTS_P2.md docs/phase2/paper_v2.md README.md

# Optional live GitHub GFM HTML verification (requires authenticated `gh` CLI):
python3 experiments/phase2/verify_paper_numbers.py \
  --summary results/phase2/summary_p2.json \
  --docs docs/phase2/RESULTS_P2.md docs/phase2/paper_v2.md README.md \
  --gh-markdown
```
