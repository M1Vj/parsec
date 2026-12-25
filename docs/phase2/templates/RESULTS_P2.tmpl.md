# PARSEC Phase 2 (v2) — Measured Experimental Results Record

> **Deterministic Artifact Guarantee:** Every empirical metric, gate verdict, confidence summary, and table in this document is rendered directly from [`summary_p2.json`]({{SUMMARY_REL_PATH}}) via `experiments/phase2/render_paper_p2.py` and verified by `experiments/phase2/verify_paper_numbers.py`. Zero numbers are hand-transcribed.

## AI Involvement & Transparency Disclosure

AI coding and research agents were heavily involved across ideation/literature review, experimental design and software implementation, remote GPU experiment orchestration, statistical verification, figure and table generation, adversarial auditing, and drafting/editing of this results record, operating under the human author's direction, oversight, and release approval. All numbers remain machine-bound to SHA-256-verified experimental archives.

## 0. Provenance & Run Configuration

| Field | Value |
| --- | --- |
| Report Contract | `{{SUMMARY_CONTRACT}}` |
| Summary File | [`summary_p2.json`]({{SUMMARY_REL_PATH}}) |
| Summary SHA-256 | `{{SUMMARY_SHA256}}` |
| Evaluated Backbone Runs (`total` / `RAID-OOD-eligible`) | `{{N_RUNS_TOTAL}}` / `{{N_RUNS_RAID_OOD}}` |
| RAID-OOD Barred Runs (Contamination Guard) | {{BARRED_RUNS_LIST}} |
| Canonical Primary `ModernBERT-large` Run (code default `clean_fit` seed 42) | `{{PRIMARY_MBERT_RUN_ID}}` |
| Canonical Primary `kev_fitted` Run (code default `clean_fit` seed 42) | `{{PRIMARY_KEV_RUN_ID}}` |
| Cluster Bootstrap Resamples / Seed | `{{BOOTSTRAP_RESAMPLES}}` / `{{BOOTSTRAP_SEED}}` |
| Holm-Bonferroni FWER $\alpha_{\text{FWER}}$ | `{{ALPHA_FWER}}` |
| Style Mondrian $K$ Candidates / Min Human Stratum Size (registered `calib_conf`; W7 enforced `calib_fit`) | `{{STYLE_K_CANDIDATES}}` / `{{MIN_HUMAN_STRATUM_SIZE}}` |
| Recorded Protocol (dated `2026-12-04`; imported with outputs in `06cf1fa`, timing recorded rather than independently proven) | [`PREREGISTRATION_P2.md`](PREREGISTRATION_P2.md) |
| Canonical Config | [`phase2_spec.yaml`](../../configs/phase2/phase2_spec.yaml) |
| Phase 1 Frozen Results (Unmodified) | [`docs/RESULTS.md`](../RESULTS.md) |

---

## 1. Recorded-Protocol Falsification Gate Scorecard (`P2-F1`–`P2-F7`)

- **Protocol Timing & Primary-Run Scope:** `PREREGISTRATION_P2.md` and `phase2_spec.yaml` record `2026-12-04`, but the repository imported protocol files and Phase 2 outputs together in commit `06cf1fa`; pre-execution timing is therefore recorded rather than independently proven. Single-run gates (`P2-F1`–`P2-F5`) evaluate `clean_fit` seed `42` (`{{PRIMARY_MBERT_RUN_ID}}`, `{{PRIMARY_KEV_RUN_ID}}`) as a code default (`_select_primary_run`), not fixed as the sole gate seed in `PREREGISTRATION_P2.md`; within `P2-F1`, `clean_best_ece_db` (`{{H1_CLEAN_BEST_ECE}}`) uses the minimum across eligible non-barred models while its remaining metrics and p-value use primary seed `42`.
- **Gate Tally:** `{{GATES_PASSED_COUNT}}` passed, `{{GATES_KILLED_COUNT}}` killed, `{{GATES_FAILED_COUNT}}` failed, `{{GATES_PENDING_COUNT}}` pending (`not_yet_run`).
- **Holm-Bonferroni FWER ($\alpha_{\text{FWER}} = {{ALPHA_FWER}}$) & Multiple-Testing Scope:** `{{HOLM_GATE_TESTS_REJECTED}}` of `{{HOLM_GATE_TESTS_TOTAL}}` primary gate-family two-sided tests reject (`p_holm` in the gate table below; covers only those five single-metric tests, not every sub-criterion or seed, and includes an adverse-direction rejection on `P2-F6`). In the pooled per-run diagnostic family (`{{HOLM_TESTS_TOTAL}}` tests), `{{HOLM_TESTS_REJECTED}}` reject automatically because `n_resamples={{BOOTSTRAP_RESAMPLES}}` imposes a minimum two-sided Monte Carlo floor of `{{HOLM_FLOOR_P_RAW}}` (step-down product `{{HOLM_FLOOR_PRODUCT}} > {{ALPHA_FWER}}`).

{{TABLE_GATES}}

- **What each reported gate p-value actually tests:**
  - `P2-F1`: two-sided `source_id`-clustered bootstrap difference in `ECE_db` (`eval_dipper_paraphrase` minus `eval_clean_id`) on `{{PRIMARY_MBERT_RUN_ID}}` (does not separately test `risk@1%FPR`; `eval_clean_id` covers ID generators only whereas `eval_dipper_paraphrase` pools ID and OOD generators, combining paraphrase and generator shift; `P2-F1`'s clean-calibration threshold checks `clean_best_ece_db={{H1_CLEAN_BEST_ECE}}` as the minimum over eligible non-barred models rather than primary seed `42` alone).
  - `P2-F2`: threshold-only check on `{{PRIMARY_KEV_RUN_ID}}` vs. `{{PRIMARY_MBERT_RUN_ID}}` (no hypothesis test).
  - `P2-F3`: two-sided `source_id`-clustered paired bootstrap difference in overall unseen OOD trajectory `ECE_db` (`D-QATS` minus `Global T-scaling`) on `{{PRIMARY_MBERT_RUN_ID}}` (Global T-scaling fits on clean `calib_fit` only vs. `calib_fit` $\cup$ `calib_traj` for D-QATS, so this test does not isolate dose conditioning alone; does not test Brier, Static QATS, or monotonic abstention in the `{{HOLM_GATE_TESTS_TOTAL}}`-test gate family).
  - `P2-F4`: two-sided `source_id`-clustered paired bootstrap difference in pooled ESL-only human FPR (`ss_mcp_h3a` minus `{{H3A_P_COMPARATOR}}`) on `{{PRIMARY_MBERT_RUN_ID}}` (identically zero under `K = 1`; no paired test against `length_mcp_2505_05084` is archived).
  - `P2-F5`: two-sided `source_id`-clustered paired bootstrap difference in selective-classification `AURC` (`ss_wcp_full` minus `MahalanobisOODGate`, both scoring shared D-QATS probabilities `p_for_h3` at Global T-scaling's `tau_cal` rather than D-QATS's own 1%-FPR threshold `tau_dq`, so AURC compares selective-confidence ranking only under that fixed archived rule) on the 100%-shifted stream (`rate_100pct`) for `{{PRIMARY_MBERT_RUN_ID}}` (tests `rate_100pct` AURC only, not stream coverage).
  - `P2-F6`: two-sided `source_id`-clustered paired bootstrap difference in `eval_vel` paraphrase `ECE_db` (`vel - base = {{H4_PARA_ECE_PAIRED_DIFF}}`); when `vel - base > 0` (`+0.0069` on the archived run), rejection reflects a small adverse worsening of paraphrase `ECE_db`, not an improvement, and does not test ESL FPR.
  - `P2-F7`: deterministic engineering and preservation checks (no hypothesis test; archived `pytest_passed={{P2_F7_PYTEST_OK}}` is a retrospective receipt added in `0bbd5da` without an archived test log, distinct from running `pytest` on the current checkout).

### 1.1 Complete Holm-Bonferroni Diagnostic Family

{{TABLE_HOLM_ALL}}

---

## 2. Pillar 1 (H1): Scale Replication, Authentic `kev_fitted` & Dual Unicode Policy

- **Gate `P2-F1` (H1a Scale Replication):** status `{{GATE_P2_F1_STATUS}}` (`p_raw={{GATE_P2_F1_P_RAW}}`, `p_holm={{GATE_P2_F1_P_HOLM}}`, reason: `{{GATE_P2_F1_REASON}}`).
  - `P2-F1` clean-calibration check (`clean_best_ece_db`): `{{H1_CLEAN_BEST_ECE}}` (minimum clean ID `ECE_db` across all eligible non-barred models; remaining `P2-F1` metrics and p-value use primary seed `42` below).
  - Primary `ModernBERT-large` (`{{PRIMARY_MBERT_RUN_ID}}`): clean ID (`eval_clean_id`, ID generators only) `ECE_db={{H1_MBERT_CLEAN_ECE}}`, `AUROC={{H1_MBERT_CLEAN_AUROC}}`, transferred `risk@1%FPR={{H1_MBERT_CLEAN_RISK_1PCT}}`, `TPR@1%FPR={{H1_MBERT_CLEAN_TPR_1PCT}}`; clean OOD `ECE_db={{H1_MBERT_OOD_ECE}}`, `TPR@1%FPR={{H1_MBERT_OOD_TPR_1PCT}}`; unseen DIPPER paraphrase (`eval_dipper_paraphrase`, mixed ID + OOD generators) `ECE_db={{H1_MBERT_PARA_ECE}}`, transferred `risk@1%FPR={{H1_MBERT_PARA_RISK_1PCT}}`, `TPR@1%FPR={{H1_MBERT_PARA_TPR_1PCT}}`; MAGE OOD `ECE_db={{H1_MBERT_MAGE_ECE}}`, `TPR@1%FPR={{H1_MBERT_MAGE_TPR_1PCT}}`.
- **Gate `P2-F2` (H1b Authentic `kev_fitted`):** status `{{GATE_P2_F2_STATUS}}` (reason: `{{GATE_P2_F2_REASON}}`; threshold check on code-default seed-42 primary run; `s1337` clean `ECE_db={{H1_KEV_S1337_CLEAN_ECE}}` and `s2026` clean `ECE_db={{H1_KEV_S2026_CLEAN_ECE}}` clear `<= 0.05`).
  - Primary `kev_fitted` (`{{PRIMARY_KEV_RUN_ID}}`): clean ID `AUROC={{H1_KEV_CLEAN_AUROC}}`, `ECE_db={{H1_KEV_CLEAN_ECE}}`, clean OOD `TPR@1%FPR={{H1_KEV_OOD_TPR_1PCT}}`, OOD TPR gap vs. `ModernBERT-large` (`mbert - kev`): `{{H1_KEV_OOD_TPR_GAP}}`.
  - **W3/W4 Execution Provenance Note:** `w3_train_encoders.py` and `w4_train_kev.py` apply hardware-adaptive runtime caps (`max_length`, batch/accumulation sizing, and wall-clock training guards), and `w4_train_kev.py` loads `jaredpalmer/kev-0.8b` weights via `strict=False` warm-start inside a `try/except` block. Archived `metadata_json` confirms `max_length=1024` for `mbert_large_clean_fit_s2026` and `512` for the other five `ModernBERT-large` and four `DeBERTa-v3-large` runs, but omits GPU class, effective batch size, step completion / wall-clock guard status, W4 `max_length`, and warm-start matched-key counts; whether any run experienced training truncation or partial warm-start loading is therefore unrecorded rather than established.
- **Contamination Bar:** Runs flagged `barred_from_raid_ood_claims=true` ({{BARRED_RUNS_LIST}}) are excluded from all RAID OOD headlines, Figure 1, and Gates `P2-F1`/`P2-F2`, and are evaluated OOD strictly on unseen paraphrasers (`OLMo-2` / `Mistral`), ESL corpora, and `MAGE`.

### 2.1 Multi-Seed Aggregated Summary (Mean ± Std Across Seeds)

{{TABLE_SEED_AGGREGATES}}

### 2.2 Main Backbone & Calibration Table (Per-Run Breakdown)

{{TABLE_MAIN}}

### 2.3 Dual Raw vs. Inference-NFKC Unicode Normalization Audit (`arXiv:2610.00883` Policy)

Per the recorded P0-2 policy (`train_normalize: false`), training never applies Unicode normalization to prevent the 35.4% duplicate-sibling collapse reported by `DeBERTa-ConPara` (`arXiv:2610.00883`). Primary `ModernBERT-large` (`{{PRIMARY_MBERT_RUN_ID}}`) shifts from raw `homoglyph` `TPR@1%FPR={{H1_UNICODE_PRIMARY_HOMOGLYPH_RAW_TPR}}` to inference-NFKC `{{H1_UNICODE_PRIMARY_HOMOGLYPH_NFKC_TPR}}`, and from raw `zero_width_space` `TPR@1%FPR={{H1_UNICODE_PRIMARY_ZWS_RAW_TPR}}` to inference-NFKC `{{H1_UNICODE_PRIMARY_ZWS_NFKC_TPR}}`.

{{TABLE_UNICODE_AUDIT}}

---

## 3. Pillar 2 (H2): Bidirectional Multi-Dose Paraphrase Survival (k = 0 to 4) & D-QATS

- **Gate `P2-F3` (H2 D-QATS):** status `{{GATE_P2_F3_STATUS}}` (`p_raw={{GATE_P2_F3_P_RAW}}`, `p_holm={{GATE_P2_F3_P_HOLM}}`, reason: `{{GATE_P2_F3_REASON}}`).
- **Calibration-Split Scope & Same-Data Comparators:** Global T-scaling is fitted strictly on clean `calib_fit`, whereas D-QATS and the other recalibrators (`platt`, `dirichlet`, `isotonic`, `spline`, `static_qats`) are fitted on `calib_fit` $\cup$ `calib_traj`. The `{{H2_REL_ECE_VS_TEMP}}` relative OOD `ECE_db` reduction vs. Global T-scaling is therefore not attributable solely to dose conditioning. On the same `calib_fit` $\cup$ `calib_traj` split, D-QATS (`{{H2_DQATS_OOD_ECE}}`) improves `{{H2_REL_ECE_VS_STATIC_QATS}}` over Static QATS (`{{H2_SQATS_OOD_ECE}}`) while lagging shift-blind Platt (`{{H2_PLATT_OOD_ECE}}`), spline (`{{H2_SPLINE_OOD_ECE}}`), and isotonic (`{{H2_ISOTONIC_OOD_ECE}}`) recalibration (as well as Dirichlet; see table below).
- **Primary Run (`{{PRIMARY_MBERT_RUN_ID}}`) Cross-Paraphraser OOD Summary (`OLMo-2-7B` + `Mistral-7B-v0.3`):**
  - Overall OOD trajectory `ECE_db`: Global T-scaling (`calib_fit` only) `{{H2_TSCALE_OOD_ECE}}` vs. same-split (`calib_fit` $\cup$ `calib_traj`) Static QATS `{{H2_SQATS_OOD_ECE}}`, Platt `{{H2_PLATT_OOD_ECE}}`, spline `{{H2_SPLINE_OOD_ECE}}`, isotonic `{{H2_ISOTONIC_OOD_ECE}}`, and D-QATS `{{H2_DQATS_OOD_ECE}}` (relative reduction vs. Global T-scaling: `{{H2_REL_ECE_VS_TEMP}}`; vs. Static QATS: `{{H2_REL_ECE_VS_STATIC_QATS}}`).
  - Overall OOD trajectory Brier: Global T-scaling `{{H2_TSCALE_OOD_BRIER}}` vs. D-QATS `{{H2_DQATS_OOD_BRIER}}` (relative reduction: `{{H2_REL_BRIER_VS_TEMP}}`).
  - Dose transfer Spearman $\rho$: `{{H2_DOSE_SPEARMAN_RHO}}`; clean ID `ECE_db` drift: `{{H2_CLEAN_ECE_DRIFT}}`; monotonic abstention at $k \in \{1, 2\}$ (`risk@cov0.8 < risk@cov1.0`): `{{H2_MONOTONIC_ABSTENTION_K12}}`.
  - D-QATS `ECE_db` by dose ($k = 0, 1, 2, 3, 4$): `{{H2_DQATS_K0_ECE}}` / `{{H2_DQATS_K1_ECE}}` / `{{H2_DQATS_K2_ECE}}` / `{{H2_DQATS_K3_ECE}}` / `{{H2_DQATS_K4_ECE}}` (Global T-scaling: `{{H2_TSCALE_K0_ECE}}` / `{{H2_TSCALE_K1_ECE}}` / `{{H2_TSCALE_K2_ECE}}` / `{{H2_TSCALE_K3_ECE}}` / `{{H2_TSCALE_K4_ECE}}`).

{{TABLE_SURVIVAL}}

![Figure 2: Bidirectional Multi-Dose Paraphrase Survival Curves (k=0..4) with Semantic Cosine Similarity]({{FIG2_PATH}})

---

## 4. Pillar 3 (H3a): Style-Stratified Mondrian (`SS-MCP`) ESL Fairness & Negative Control

- **Gate `P2-F4` (H3a `SS-MCP` ESL Fairness + Negative Control):** status `{{GATE_P2_F4_STATUS}}` (`p_raw={{GATE_P2_F4_P_RAW}}`, `p_holm={{GATE_P2_F4_P_HOLM}}`, reason: `{{GATE_P2_F4_REASON}}`). The archived p-value compares `SS-MCP` with `{{H3A_P_COMPARATOR}}`; no paired test against `length_mcp_2505_05084` is recorded.
- **Pipeline Kill, `calib_fit` vs. Registered `calib_conf` Floor, & Shared H3 Probabilities:** Although `PREREGISTRATION_P2.md` registered `min_human_stratum_size >= {{MIN_HUMAN_STRATUM_SIZE}}` on `calib_conf` (`2,952` clean human rows), Stage W7 enforced it on the smaller `calib_fit` split (`2,028` clean human rows), collapsing `SS-MCP` to `K = 1` across `{{H3A_K1_RUNS_COUNT}}` of `{{H3A_RUNS_EVALUATED_COUNT}}` evaluated runs and matching `global_split` worst-group ESL FPR in `{{H3A_MATCH_GLOBAL_WORST_ESL_COUNT}}` of `{{H3A_RUNS_EVALUATED_COUNT}}` runs. **`P2-F4` is therefore a pipeline kill and the multistratum effect of active style stratification is not evaluable — not evidence against active style stratification.** In addition, all five conformal variants consume shared D-QATS probabilities `p_for_h3`, limiting causal attribution between D-QATS and conformal defenses.
- **Primary Run (`{{PRIMARY_MBERT_RUN_ID}}`) Headlines ($\alpha = 0.01$, Stage-1 selected `K = {{H3A_SELECTED_K}}`):**
  - Worst-group ESL FPR: Global Split `{{H3A_GLOBAL_WORST_ESL_FPR}}` vs. `length_mcp_2505_05084` (length-binned, abstaining `SSWCP` proxy, not standalone forced-binary `LengthBinnedMCP` of `arXiv:2505.05084`) `{{H3A_LENGTH_MCP_WORST_ESL_FPR}}` vs. `SS-MCP` `{{H3A_SS_MCP_WORST_ESL_FPR}}` (worst group: `{{H3A_SS_MCP_WORST_ESL_GROUP}}`).
  - Native-Academic Negative Control (`PERSUADE 2.0` native `{{H3A_SS_MCP_REF_FPR}}` + `LOCNESS N.dev` `{{H3A_LOCNESS_NEG_CTRL_FPR}}` + RAID `abstracts`/`poetry` `{{H3A_RAID_AP_NEG_CTRL_FPR}}`): composite abstention rate `{{H3A_NEG_CTRL_ABSTENTION}}`, composite FPR `{{H3A_NEG_CTRL_FPR}}` (vs. `length_mcp_2505_05084` `{{H3A_LENGTH_MCP_NEG_CTRL_FPR}}`).
  - Signed vs. clipped reference gap, `length_mcp_2505_05084` proxy behavior & essay-domain overflagging: signed ESL-minus-native gap (`{{H3A_SS_MCP_WORST_ESL_GROUP}}` minus `{{H3A_SS_MCP_REF_GROUP}}`) is `{{H3A_SS_MCP_SIGNED_REF_GAP}}` for `SS-MCP` (clipped `ref_gap` `{{H3A_SS_MCP_REF_GAP}}`) vs. `{{H3A_LENGTH_MCP_SIGNED_REF_GAP}}` (clipped `{{H3A_LENGTH_MCP_REF_GAP}}`) for `length_mcp_2505_05084`; relative gap reduction is `{{H3A_REL_GAP_REDUCTION}}`. Because `{{H3A_SS_MCP_REF_GROUP}}` native student essays are flagged at `{{H3A_SS_MCP_REF_FPR}}` while RAID `abstracts`/`poetry` stays at `{{H3A_RAID_AP_NEG_CTRL_FPR}}`, this primary-run failure reflects essay-domain overflagging rather than evidence of ESL-specific harm exceeding native student writers. In Stage W7, `length_mcp_2505_05084` runs through abstaining class-conditional `SSWCP(use_length_mcp=True)` rather than forced-binary `LengthBinnedMCP`; it recorded lower worst-group ESL and negative-control FPR alongside small-bin unbounded quantiles (`tau = +inf`) and elevated abstention (reported descriptively, without claiming a causal explanation).
  - Clean AI TPR loss: `{{H3A_CLEAN_AI_TPR_LOSS}}`; `perplexity_misspelling` extra FN: `{{H3A_TYPO_EXTRA_FN}}`.

{{TABLE_ESL}}

![Figure 1: Native vs. Raw ESL vs. Human-Edited ESL FPR Disparity Across Detectors and Conformal Defenses]({{FIG1_PATH}})

---

## 5. Pillar 3 (H3b): Composed `SS-WCP` Across Mixed Contamination Streams

- **Gate `P2-F5` (H3b `PS-WCP` / Composed `SS-WCP` Shift Coverage):** status `{{GATE_P2_F5_STATUS}}` (`p_raw={{GATE_P2_F5_P_RAW}}`, `p_holm={{GATE_P2_F5_P_HOLM}}`, reason: `{{GATE_P2_F5_REASON}}`).
- **Primary Run (`{{PRIMARY_MBERT_RUN_ID}}`) Headlines ($\alpha = 0.10$, target coverage band $[0.87, 0.95]$):**
  - Composed `ss_wcp_full` marginal coverage: 100% pure `{{H3B_COV_PURE_100}}`, 30%-mixed `{{H3B_COV_MIXED_30}}`, 10%-mixed `{{H3B_COV_MIXED_10}}`.
  - Minimum Kish effective sample size ratio $n_{\text{eff}}/n_{\text{conf}}$ across all three streams: `{{H3B_MIN_NEFF_RATIO}}`; empirical weight-deviation diagnostic on 100% pure stream (`0.5 * mean(|w_norm * n - 1|)` on `calib_conf` weights, stored under `tv_bound` and inspired by Barber et al., `arXiv:2202.13415`; not a formal population TV coverage bound and `0.0000` for unweighted variants): `{{H3B_TV_BOUND_100}}`.
  - Selective risk AURC (100% pure stream): `ss_wcp_full={{H3B_SS_WCP_AURC_100}}` vs. Mahalanobis OOD gate `{{H3B_MAHAL_AURC_100}}` (relative AURC reduction: `{{H3B_REL_AURC_VS_MAHAL}}`; both score shared D-QATS probabilities `p_for_h3` at Global T-scaling's `tau_cal` rather than D-QATS's own 1%-FPR threshold `tau_dq` — the same mismatch applies to `ss_wcp` and `mahalanobis_ood` curves in `defense_pareto`, whereas `defense_pareto`'s standalone `dqats` curve uses `tau_dq` — so H3b and `defense_pareto` AURC values compare selective-confidence ranking only under that archived threshold rule, with `ss_wcp_full` identical to `ps_wcp_h3b` under `K = 1`; gate `P2-F5` p-value tests this `rate_100pct` AURC difference only). In the archived primary run, Global Split, SS-MCP and PS-WCP tie SS-WCP exactly on this stream. The gain over Mahalanobis is shared by all four. Their abstentions on the primary run are empty sets across the three streams. See the [archive audit](ARCHIVE_AUDIT.md) for the decomposition and the overlap between the velocity pilot and evaluation samples.

{{TABLE_DEFENSES}}

![Figure 3: Selective-Classification AURC / Risk-Coverage and Defense Pareto Frontier Across Defenses]({{FIG3_PATH}})

---

## 6. Pillar 4 (H4): Early-Kill Gated Manifold Contraction Velocity

- **Gate `P2-F6` (H4 Manifold Contraction Velocity Booster):** status `{{GATE_P2_F6_STATUS}}` (`p_raw={{GATE_P2_F6_P_RAW}}`, `p_holm={{GATE_P2_F6_P_HOLM}}`, reason: `{{GATE_P2_F6_REASON}}`).
- **Execution Status:** `available={{H4_AVAILABLE}}`, `pilot_verdict={{H4_PILOT_VERDICT}}` — {{H4_STATUS_NOTE}}
- **Pilot & Full Metrics:** Burst-1 pilot `AUROC={{H4_PILOT_AUROC}}` (1,000-doc pilot contrasting `eval_esl` human essays against a RAID AI pool of clean and paraphrase rows sampled from `eval_vel`, confounding domain with class and overlapping the 6,000-doc `eval_vel` evaluation split, even though `calib_vel` is `source_id`-disjoint from `eval_vel`); in Stage W7, velocity-augmented D-QATS fits with `dose_targets=None` (unsupervised standardized RMS magnitude of `[v, s2, dppl]`, not a supervised dose regressor) and sets both 1%-FPR thresholds (`tau_base`, `tau_vel`) in-sample on `calib_vel`. On `eval_vel`, ESL FPR baseline `{{H4_ESL_FPR_BASE}}` vs. velocity-augmented `{{H4_ESL_FPR_VEL}}` (relative reduction `{{H4_REL_ESL_FPR_REDUCTION}}`); single-pass RAID paraphrase `ECE_db` (stored in JSON under legacy `rel_k2_ece_reduction`/`abs_k2_ece_gain` keys) baseline `{{H4_PARA_ECE_BASE}}` vs. velocity-augmented `{{H4_PARA_ECE_VEL}}` (`vel - base = {{H4_PARA_ECE_PAIRED_DIFF}}`, relative reduction `{{H4_REL_K2_ECE_REDUCTION}}`, absolute gain `{{H4_ABS_K2_ECE_GAIN}}`; `P2-F6` two-sided p-value tests this single-pass RAID paraphrase `ECE_db` difference, so rejection on the archived run reflects an adverse worsening rather than a gain).

{{TABLE_H4_VELOCITY}}

![Figure 4: Authentic kev_fitted vs. Encoders, H4 Velocity Gate, and Dual Raw/NFKC Unicode Audit Diagnostics]({{FIG4_PATH}})

---

## 7. Engineering Gate (`P2-F7`) & Automated Verification

- **Gate `P2-F7` (Engineering & Phase 1 Preservation):** status `{{GATE_P2_F7_STATUS}}` (reason: `{{GATE_P2_F7_REASON}}`).
  - **Archived Passing Sub-Checks & Retrospective `pytest` Receipt:** pure-NumPy core AST check (`pure_numpy_core={{P2_F7_PURE_NUMPY_OK}}`), frozen Phase 1 preservation (`phase1_frozen_clean={{P2_F7_PHASE1_CLEAN_OK}}`), and `pytest_passed={{P2_F7_PYTEST_OK}}`. The archived `pytest` receipt (`rc=0`) was added retrospectively in commit `0bbd5da` without an archived test log and is distinct from running `pytest` directly on the current checkout (a fresh CLI `w7_run_analysis.py` rerun fails closed with `pytest` unverified).
  - **Failing sub-check (storage hygiene):** `storage_hygiene_ok={{P2_F7_STORAGE_OK}}`. At the archived checkpoint, tracked files under `results/phase2/` totaled `{{P2_F7_TRACKED_MB}}` MB across `{{P2_F7_TRACKED_FILES}}` files (the 23 `.npz` prediction archives alone total `320.3` MB), exceeding the recorded `{{P2_F7_STORAGE_LIMIT_MB}}` MB limit. The original implementation assumed both storage and test success; the corrected gate requires measured evidence for each condition.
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
