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
| Canonical Primary `ModernBERT-large` Run | `{{PRIMARY_MBERT_RUN_ID}}` |
| Canonical Primary `kev_fitted` Run | `{{PRIMARY_KEV_RUN_ID}}` |
| Cluster Bootstrap Resamples / Seed | `{{BOOTSTRAP_RESAMPLES}}` / `{{BOOTSTRAP_SEED}}` |
| Holm-Bonferroni FWER $\alpha_{\text{FWER}}$ | `{{ALPHA_FWER}}` |
| Style Mondrian $K$ Candidates / Min Human Stratum Size (P0-1) | `{{STYLE_K_CANDIDATES}}` / `{{MIN_HUMAN_STRATUM_SIZE}}` |
| Pre-Registered Protocol | [`PREREGISTRATION_P2.md`](PREREGISTRATION_P2.md) |
| Canonical Config | [`phase2_spec.yaml`](../../configs/phase2/phase2_spec.yaml) |
| Phase 1 Frozen Results (Unmodified) | [`docs/RESULTS.md`](../RESULTS.md) |

---

## 1. Pre-Registered Falsification Gate Scorecard (`P2-F1`–`P2-F7`)

- **Gate Tally:** `{{GATES_PASSED_COUNT}}` passed, `{{GATES_KILLED_COUNT}}` killed, `{{GATES_FAILED_COUNT}}` failed, `{{GATES_PENDING_COUNT}}` pending (`not_yet_run`).
- **Holm-Bonferroni FWER ($\alpha_{\text{FWER}} = {{ALPHA_FWER}}$):** `{{HOLM_GATE_TESTS_REJECTED}}` of `{{HOLM_GATE_TESTS_TOTAL}}` primary gate-family tests rejected (`p_holm` in the gate table below); `{{HOLM_TESTS_REJECTED}}` of `{{HOLM_TESTS_TOTAL}}` pooled per-run diagnostic tests rejected after step-down FWER adjustment (`n_resamples={{BOOTSTRAP_RESAMPLES}}` Monte Carlo floor `{{HOLM_FLOOR_P_RAW}}`, step-down product `{{HOLM_FLOOR_PRODUCT}}`).

{{TABLE_GATES}}

### 1.1 Complete Holm-Bonferroni Confirmatory Family

{{TABLE_HOLM_ALL}}

---

## 2. Pillar 1 (H1): Scale Replication, Authentic `kev_fitted` & Dual Unicode Policy

- **Gate `P2-F1` (H1a Scale Replication):** status `{{GATE_P2_F1_STATUS}}` (`p_raw={{GATE_P2_F1_P_RAW}}`, `p_holm={{GATE_P2_F1_P_HOLM}}`, reason: `{{GATE_P2_F1_REASON}}`).
  - Best non-barred clean ID `ECE_db`: `{{H1_CLEAN_BEST_ECE}}`.
  - Primary `ModernBERT-large` (`{{PRIMARY_MBERT_RUN_ID}}`): clean ID `ECE_db={{H1_MBERT_CLEAN_ECE}}`, `AUROC={{H1_MBERT_CLEAN_AUROC}}`, transferred `risk@1%FPR={{H1_MBERT_CLEAN_RISK_1PCT}}`, `TPR@1%FPR={{H1_MBERT_CLEAN_TPR_1PCT}}`; clean OOD `ECE_db={{H1_MBERT_OOD_ECE}}`, `TPR@1%FPR={{H1_MBERT_OOD_TPR_1PCT}}`; unseen DIPPER paraphrase `ECE_db={{H1_MBERT_PARA_ECE}}`, transferred `risk@1%FPR={{H1_MBERT_PARA_RISK_1PCT}}`, `TPR@1%FPR={{H1_MBERT_PARA_TPR_1PCT}}`; MAGE OOD `ECE_db={{H1_MBERT_MAGE_ECE}}`, `TPR@1%FPR={{H1_MBERT_MAGE_TPR_1PCT}}`.
- **Gate `P2-F2` (H1b Authentic `kev_fitted`):** status `{{GATE_P2_F2_STATUS}}` (reason: `{{GATE_P2_F2_REASON}}`).
  - Primary `kev_fitted` (`{{PRIMARY_KEV_RUN_ID}}`): clean ID `AUROC={{H1_KEV_CLEAN_AUROC}}`, `ECE_db={{H1_KEV_CLEAN_ECE}}`, clean OOD `TPR@1%FPR={{H1_KEV_OOD_TPR_1PCT}}`, OOD TPR gap vs. `ModernBERT-large` (`mbert - kev`): `{{H1_KEV_OOD_TPR_GAP}}`.
- **Contamination Bar:** Runs flagged `barred_from_raid_ood_claims=true` ({{BARRED_RUNS_LIST}}) are excluded from all RAID OOD headlines, Figure 1, and Gates `P2-F1`/`P2-F2`, and are evaluated OOD strictly on unseen paraphrasers (`OLMo-2` / `Mistral`), ESL corpora, and `MAGE`.

### 2.1 Multi-Seed Aggregated Summary (Mean ± Std Across Seeds)

{{TABLE_SEED_AGGREGATES}}

### 2.2 Main Backbone & Calibration Table (Per-Run Breakdown)

{{TABLE_MAIN}}

### 2.3 Dual Raw vs. Inference-NFKC Unicode Normalization Audit (`arXiv:2610.00883` Policy)

Per the pre-registered P0-2 policy (`train_normalize: false`), training never applies Unicode normalization to prevent the 35.4% duplicate-sibling collapse reported by `DeBERTa-ConPara` (`arXiv:2610.00883`). Primary `ModernBERT-large` (`{{PRIMARY_MBERT_RUN_ID}}`) shifts from raw `homoglyph` `TPR@1%FPR={{H1_UNICODE_PRIMARY_HOMOGLYPH_RAW_TPR}}` to inference-NFKC `{{H1_UNICODE_PRIMARY_HOMOGLYPH_NFKC_TPR}}`, and from raw `zero_width_space` `TPR@1%FPR={{H1_UNICODE_PRIMARY_ZWS_RAW_TPR}}` to inference-NFKC `{{H1_UNICODE_PRIMARY_ZWS_NFKC_TPR}}`.

{{TABLE_UNICODE_AUDIT}}

---

## 3. Pillar 2 (H2): Bidirectional Multi-Dose Paraphrase Survival ($k = 0 \dots 4$) & D-QATS

- **Gate `P2-F3` (H2 D-QATS):** status `{{GATE_P2_F3_STATUS}}` (`p_raw={{GATE_P2_F3_P_RAW}}`, `p_holm={{GATE_P2_F3_P_HOLM}}`, reason: `{{GATE_P2_F3_REASON}}`).
- **Primary Run (`{{PRIMARY_MBERT_RUN_ID}}`) Cross-Paraphraser OOD Summary (`OLMo-2-7B` + `Mistral-7B-v0.3`):**
  - Overall OOD trajectory `ECE_db`: Global T-scaling `{{H2_TSCALE_OOD_ECE}}` vs. Static QATS `{{H2_SQATS_OOD_ECE}}` vs. D-QATS `{{H2_DQATS_OOD_ECE}}` (relative reduction vs. Global T-scaling: `{{H2_REL_ECE_VS_TEMP}}`; vs. Static QATS: `{{H2_REL_ECE_VS_STATIC_QATS}}`).
  - Overall OOD trajectory Brier: Global T-scaling `{{H2_TSCALE_OOD_BRIER}}` vs. D-QATS `{{H2_DQATS_OOD_BRIER}}` (relative reduction: `{{H2_REL_BRIER_VS_TEMP}}`).
  - Dose transfer Spearman $\rho$: `{{H2_DOSE_SPEARMAN_RHO}}`; clean ID `ECE_db` drift: `{{H2_CLEAN_ECE_DRIFT}}`; monotonic abstention at $k \in \{1, 2\}$ (`risk@cov0.8 < risk@cov1.0`): `{{H2_MONOTONIC_ABSTENTION_K12}}`.
  - D-QATS `ECE_db` by dose ($k = 0, 1, 2, 3, 4$): `{{H2_DQATS_K0_ECE}}` / `{{H2_DQATS_K1_ECE}}` / `{{H2_DQATS_K2_ECE}}` / `{{H2_DQATS_K3_ECE}}` / `{{H2_DQATS_K4_ECE}}` (Global T-scaling: `{{H2_TSCALE_K0_ECE}}` / `{{H2_TSCALE_K1_ECE}}` / `{{H2_TSCALE_K2_ECE}}` / `{{H2_TSCALE_K3_ECE}}` / `{{H2_TSCALE_K4_ECE}}`).

{{TABLE_SURVIVAL}}

![Figure 2: Bidirectional Multi-Dose Paraphrase Survival Curves (k=0..4) with Semantic Cosine Similarity]({{FIG2_PATH}})

---

## 4. Pillar 3 (H3a): Style-Stratified Mondrian (`SS-MCP`) ESL Fairness & Negative Control

- **Gate `P2-F4` (H3a `SS-MCP` ESL Fairness + Negative Control):** status `{{GATE_P2_F4_STATUS}}` (`p_raw={{GATE_P2_F4_P_RAW}}`, `p_holm={{GATE_P2_F4_P_HOLM}}`, reason: `{{GATE_P2_F4_REASON}}`). The archived p-value compares SS-MCP with Global Split. No paired test against Length-MCP is recorded.
- **Primary Run (`{{PRIMARY_MBERT_RUN_ID}}`) Headlines ($\alpha = 0.01$, P0-1 selected `K = {{H3A_SELECTED_K}}`):**
  - Worst-group ESL FPR: Global Split `{{H3A_GLOBAL_WORST_ESL_FPR}}` vs. Length-MCP (`arXiv:2505.05084`) `{{H3A_LENGTH_MCP_WORST_ESL_FPR}}` vs. `SS-MCP` `{{H3A_SS_MCP_WORST_ESL_FPR}}` (worst group: `{{H3A_SS_MCP_WORST_ESL_GROUP}}`).
  - Relative ESL-vs-Native FPR gap reduction: `{{H3A_REL_GAP_REDUCTION}}`. The original clipped gap was `{{H3A_SS_MCP_REF_GAP}}` for SS-MCP and `{{H3A_LENGTH_MCP_REF_GAP}}` for Length-MCP. Length-MCP had lower worst-group ESL and negative-control false-positive rates.
  - Clean AI TPR loss: `{{H3A_CLEAN_AI_TPR_LOSS}}`; `perplexity_misspelling` extra FN: `{{H3A_TYPO_EXTRA_FN}}`.
  - Native-Academic Negative Control (`PERSUADE 2.0` native + `LOCNESS N.dev` + RAID `abstracts`/`poetry`): abstention rate `{{H3A_NEG_CTRL_ABSTENTION}}`, FPR `{{H3A_NEG_CTRL_FPR}}`.

{{TABLE_ESL}}

![Figure 1: Native vs. Raw ESL vs. Human-Edited ESL FPR Disparity Across Detectors and Conformal Defenses]({{FIG1_PATH}})

---

## 5. Pillar 3 (H3b): Composed `SS-WCP` Across Mixed Contamination Streams

- **Gate `P2-F5` (H3b `PS-WCP` / Composed `SS-WCP` Shift Coverage):** status `{{GATE_P2_F5_STATUS}}` (`p_raw={{GATE_P2_F5_P_RAW}}`, `p_holm={{GATE_P2_F5_P_HOLM}}`, reason: `{{GATE_P2_F5_REASON}}`).
- **Primary Run (`{{PRIMARY_MBERT_RUN_ID}}`) Headlines ($\alpha = 0.10$, target coverage band $[0.87, 0.95]$):**
  - Composed `ss_wcp_full` marginal coverage: 100% pure `{{H3B_COV_PURE_100}}`, 30%-mixed `{{H3B_COV_MIXED_30}}`, 10%-mixed `{{H3B_COV_MIXED_10}}`.
  - Minimum Kish effective sample size ratio $n_{\text{eff}}/n_{\text{conf}}$ across all three streams: `{{H3B_MIN_NEFF_RATIO}}`; Barber (`arXiv:2202.13415`) TV bound on 100% pure stream: `{{H3B_TV_BOUND_100}}`.
  - Selective risk AURC (100% pure stream): `ss_wcp_full={{H3B_SS_WCP_AURC_100}}` vs. Mahalanobis OOD gate `{{H3B_MAHAL_AURC_100}}` (relative AURC reduction: `{{H3B_REL_AURC_VS_MAHAL}}`).

{{TABLE_DEFENSES}}

![Figure 3: Selective-Classification AURC / Risk-Coverage and Defense Pareto Frontier Across Defenses]({{FIG3_PATH}})

---

## 6. Pillar 4 (H4): Early-Kill Gated Manifold Contraction Velocity

- **Gate `P2-F6` (H4 Manifold Contraction Physics Booster):** status `{{GATE_P2_F6_STATUS}}` (`p_raw={{GATE_P2_F6_P_RAW}}`, `p_holm={{GATE_P2_F6_P_HOLM}}`, reason: `{{GATE_P2_F6_REASON}}`).
- **Execution Status:** `available={{H4_AVAILABLE}}`, `pilot_verdict={{H4_PILOT_VERDICT}}` — {{H4_STATUS_NOTE}}
- **Pilot & Full Metrics:** Burst-1 pilot `AUROC={{H4_PILOT_AUROC}}`; ESL FPR baseline `{{H4_ESL_FPR_BASE}}` vs. velocity-augmented `{{H4_ESL_FPR_VEL}}` (relative reduction `{{H4_REL_ESL_FPR_REDUCTION}}`); paraphrase `ECE_db` baseline `{{H4_PARA_ECE_BASE}}` vs. velocity-augmented `{{H4_PARA_ECE_VEL}}` (relative reduction `{{H4_REL_K2_ECE_REDUCTION}}`, absolute gain `{{H4_ABS_K2_ECE_GAIN}}`).

{{TABLE_H4_VELOCITY}}

![Figure 4: Authentic kev_fitted vs. Encoders, H4 Velocity Gate, and Dual Raw/NFKC Unicode Audit Diagnostics]({{FIG4_PATH}})

---

## 7. Engineering Gate (`P2-F7`) & Automated Verification

- **Gate `P2-F7` (Engineering & Phase 1 Preservation):** status `{{GATE_P2_F7_STATUS}}` (reason: `{{GATE_P2_F7_REASON}}`). The 23 archived prediction files alone total 320.3 MB. The registered limit was 50 MB. The original implementation assumed both storage and test success. The corrected gate requires evidence for each condition.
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
