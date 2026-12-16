# PARSEC Phase 2 — Offline Archive Audit Supplement (`@0bbd5da`)

The [offline audit](../../experiments/phase2/audit_archive_p2.py) reads the summary, manifest and `metadata_json` headers of 23 prediction archives. It does not reload the prediction arrays or repeat training. The archived files have the following SHA-256 digests.

| Input | SHA-256 |
| --- | --- |
| `summary_p2.json` file bytes | `6f9c5d64c3073aae904ff2448f0042c8ee31154df2536698822296e3f38bf68d` |
| `manifest_p2.json` file bytes | `38bbb076b1f2ce0926f4f3270a445c9718362939abc9392d7830880ddc5cc178` |
| Canonical manifest payload, compact sorted JSON excluding `manifest_sha256` | `e99a7290d4d85fbede0ad53f49935c43ecb4765b7d739e3890d831e0250ce70a` |

This audit preserves the seven decisions recorded at `0bbd5da`. P2-F1 passed. P2-F2, P2-F3, P2-F4 and P2-F6 met kill criteria. P2-F5 and P2-F7 failed. The protocol and results first appeared together in the repository, so Git history does not establish the date of preregistration.

---

## 1. Independent Quantitative Verifications

### 1.1 H3b AURC Attribution (Canonical `mbert_large_clean_fit_s42`, 100% Shift)

On `mbert_large_clean_fit_s42` at `rate_100pct` (`n_stream = 2,800`, `mahalanobis_ood_aurc = 0.233669`), all four non-length conformal variants tie identically at `AURC = 0.190113`:

| Variant | AURC | Rel Gain vs Mahalanobis | Diff vs Global Split | Rel Gain vs Global Split | Coverage | Abstain | Empty p0 | Singleton p1 | Ambiguous p2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `global_split` | 0.190113 | +0.186399 | 0.000000 | 0.000000 | 0.495714 | 0.312500 | 0.312500 | 0.687500 | 0.000000 |
| `ss_mcp_h3a` | 0.190113 | +0.186399 | 0.000000 | 0.000000 | 0.495714 | 0.312500 | 0.312500 | 0.687500 | 0.000000 |
| `ps_wcp_h3b` | 0.190113 | +0.186399 | 0.000000 | 0.000000 | 0.593929 | 0.161071 | 0.161071 | 0.838929 | 0.000000 |
| `ss_wcp_full` | 0.190113 | +0.186399 | 0.000000 | 0.000000 | 0.593929 | 0.161071 | 0.161071 | 0.838929 | 0.000000 |
| `length_mcp_2505_05084` | 0.189719 | +0.188086 | -0.000394 | +0.002073 | 0.505000 | 0.307857 | 0.307857 | 0.692143 | 0.000000 |

- **Exact mechanism (`experiments/phase2/w7_run_analysis.py:724-727, 1463-1466`):** `_conformal_aurc_confidence(probs, abstain)` assigns `max(p, 1 - p) - 1.0` to abstained items and `max(p, 1 - p)` to decisive items. When `K = 1` and abstention is a lower tail of confidence (`max(p, 1 - p) < 1 - tau`), shifting the lower tail down by `1.0` preserves the exact sort order of `max(p, 1 - p)`.
- **Cross-run check (19 runs, `rate_100pct`):** `global_split == ss_mcp_h3a` in `19/19` runs; `ps_wcp_h3b == ss_wcp_full` in `19/19` runs; exact 4-way tie in `12/19` runs (including `mbert_large_clean_fit_s42`, which also ties 4-way at `rate_30pct` and `rate_10pct`); across the remaining `7/19` runs, `max |AURC(ss_wcp_full) - AURC(global_split)| = 1.07e-6` (`<= 4.50e-6` relative).
- **Qualification:** The `+18.64%` relative AURC reduction vs. Mahalanobis reported under `P2-F5` is attributable to ranking by calibrated probability margin (`max(p, 1 - p)`) rather than Mahalanobis distance; style stratification (`K = 1`) and density-ratio weighting add `0.00%` incremental AURC gain over `global_split` on the canonical run.

### 1.2 Empty vs. Ambiguous Conformal Set Decomposition

In `src/parsec/shift_conformal.py:1031-1033`, binary prediction sets $C(x) \subseteq \{0, 1\}$ satisfy $|C(x)| \in \{0, 1, 2\}$ and $\text{abstain} \equiv (|C(x)| \neq 1)$. Given archived `abstain_rate` ($a = p_0 + p_2$) and `mean_set_size` ($\mu = p_1 + 2 p_2 = 1 + p_2 - p_0$), exact algebraic inversion yields:

$$p_0 = \frac{a + 1 - \mu}{2}, \qquad p_1 = 1 - a, \qquad p_2 = \frac{a + \mu - 1}{2}$$

with simplex validity requiring $a \in [0, 1]$, $\mu \in [0, 2]$, $|\mu - 1| \le a$, and $p_0, p_1, p_2 \in [0, 1]$, $p_0 + p_1 + p_2 = 1$.

- **Full archive validity:** All `285/285` H3b cells (`19` runs $\times$ `3` streams $\times$ `5` variants) pass all validity checks (`0` violations); `241/285` have nonzero empty sets ($p_0 > 0$) and `91/285` have nonzero ambiguous sets ($p_2 > 0$).
- **Canonical `mbert_large_clean_fit_s42` (`ss_wcp_full` and the other 3 non-length variants):** Across `rate_10pct` (`a = 0.109242`, `mu = 0.890758`), `rate_30pct` (`a = 0.136826`, `mu = 0.863174`), and `rate_100pct` (`a = 0.161071`, `mu = 0.838929`), **`p2 = 0.000000` (0% ambiguous `{0, 1}` sets)** and **`p0 = abstain_rate` (100% empty sets `|C(x)| = 0`)**. Because every calibrated threshold satisfies $\tau < 0.5$ (`0.1768`–`0.2312`), $1 - \tau > 0.5$, making simultaneous inclusion of both binary classes impossible. Density-ratio weighting raises `rate_100pct` coverage from `0.4957` (`global_split`) to `0.5939` (`ss_wcp_full`) by raising $\tau$ from `0.1770` to `0.2312`, which *reduces* empty-set abstention from `31.25%` to `16.11%` rather than widening sets into `{0, 1}` ambiguity.

### 1.3 H4 Test Direction and Holm Qualification (`P2-F6`)

- **Direction of effect:** On `eval_vel` (`n_calib_vel = 2,000`, `n_eval_vel = 6,000`), velocity-augmented D-QATS *worsens* paraphrase `ECE_db` from `0.230490` (`para_ece_base`) to `0.237426` (`para_ece_vel`): `diff_point = +0.006935` (`abs_k2_ece_gain = -0.006935`, `rel_k2_ece_reduction = -0.030090`), 95% cluster-bootstrap CI `[+0.003511, +0.010412]`, `p_greater = 0.000500` (velocity worse), `p_less = 1.000000` (velocity better), `p_two_sided = 0.001000`. ESL FPR also worsens (`0.795333 -> 0.801333`, `rel_esl_fpr_reduction = -0.007544`).
- **Holm significance nuance (`w7_run_analysis.py:2547`):** `P2-F6` passes `p_two_sided = 0.001000` into `holm_bonferroni.gate_family`, producing `p_holm = 0.004998` and `reject = true`. That rejection reflects statistically significant *degradation*, not improvement. The formal gate decision (`status = kill`, `reason = latency_unjustified_kill`, `pilot_verdict = PILOT_PASS`) is unaffected and preserved.

### 1.4 Universal `K = 1` Style-Mondrian Fallback

Across all `19/19` runs and all `152/152` guarded `SS-MCP`/`SS-WCP` fits (`8` per run across H3a and H3b), `selected_k = 1` and `fallback_to_k1 = true`. Every candidate $K \in \{4, 6\}$ reports `effective_k = 1`, `valid = false` because `fit_style_clusters()` (`src/parsec/shift_conformal.py:513-535`) already falls back to $K = 1$ on `calib_fit` (`n = 6,084`, `n_human = 2,028`) when K-means++ produces a cluster below `min_stratum_size = 250`. Consequently, in all `57/57` H3b run-stream pairs, `ss_mcp_h3a` is identical to `global_split` and `ss_wcp_full` is identical to `ps_wcp_h3b`.

### 1.5 Metadata-Only Audit of the 23 NPZ Prediction Archives

Inspected strictly via `np.load(path, allow_pickle=False)` reading ONLY `z["metadata_json"]` (`0` large arrays loaded):

- **Inventory & parity:** `23` `.npz` files (`19` backbone runs + `4` H4 shards `h4_velocity_s0of4.npz`..`s3of4.npz`, `n_docs = 2,000` each = `8,000` total), matching `manifest_p2.json["inputs"]` (`0` missing, `0` extra) and matching `summary_p2.json["runs"][run_id]["meta"]` (`0` mismatches).
- **`max_length` heterogeneity:** Five of six `ModernBERT-large` runs record `max_length = 512`; only `mbert_large_clean_fit_s2026` records `max_length = 1024`. All four `DeBERTa-v3-large` runs and `ext_radar` record `max_length = 512`. `kev_fitted_*` (`6` files), `ext_desklib`, `zs_surprisal`, and `h4_velocity_*` (`4` shards) do not record `max_length` in `metadata_json`.
- **Seed completeness:** `deberta_large_para_aug` has `1` seed (`s42` only); `deberta_large_clean_fit`, `mbert_large_clean_fit`, `mbert_large_para_aug`, `kev_fitted_clean_fit`, and `kev_fitted_para_aug` each have `3` seeds (`42, 1337, 2026`).
- **Contamination & label flags:** `ext_desklib` records `barred_from_raid_ood_claims = true`, `trained_on_raid = true`; `ext_radar` records `inverted_label_fix_applied = true`, `trained_on_raid = false`; `zs_surprisal` records `trained_on_raid = false`, `tokenizer_sha256_prefix16 = c0382117ea329cdf`; all four H4 shards record `backbone_ckpt = /content/parsec_work/ckpt/mbert_large_clean_fit_s42`, `micro_paraphraser = Qwen/Qwen3-4B`, `ppl_model = Qwen/Qwen2.5-1.5B`, `m = 4`.

---

## 2. Source-Confirmed Methodological Limitations

1. **Density-Ratio Target Scoring Is Transductive (In-Sample 4/5 Folds), Not Held-Out:** In `experiments/phase2/w7_run_analysis.py` (`1185/1215` H3a, `1438/1458` H3b, `1538/1559` defense Pareto), the exact evaluation feature matrix (`shift_feats[m_esl]`, `shift_feats[s_idx]`, `shift_feats[pareto_idx]`) is passed as `X_shift_unlabeled` to `fit_density_ratio_irls()` (`src/parsec/shift_conformal.py:223-360`), and `predict_density_ratio()` then scores that same target matrix by averaging all `5` fold models. While `calib_fit` has an out-of-fold diagnostic (`oof_weights_calib_fit`), every target point was present in `4` of the `5` training folds when scored. Do **not** describe target-batch weighting or `SS-WCP`/`PS-WCP` target scores as held-out out-of-sample density-ratio evaluation.
2. **Pilot domain and sample overlap.** The pilot sampled 500 human ESL essays and 500 AI texts from the clean and paraphrased RAID pools (`experiments/phase2/w6_h4_velocity.py:522–538`). Both source and authorship changed between classes. The pilot AUROC cannot isolate contraction velocity from domain differences. The full evaluation reused all 1,000 pilot documents within the 6,000-row `eval_vel` split.
3. **Single-Pass RAID Paraphrase Proxy in H4 (`eval_paraphrase` Reported as `k = 2`):** `experiments/phase2/w1_data_spine.py:789-834` populates `vel_roots.parquet`'s `eval_paraphrase` stratum (`1,000` human + `1,000` AI) with single-pass RAID DIPPER rows (`attack == "paraphrase"`), noting it as a placeholder slot that could later be replaced with W2 $k = 1, 2$ unseen paraphrases. No downstream script replaced it; `w6_h4_velocity.py` and `w7_run_analysis.py:1768, 1853-1854` evaluate this single-pass RAID paraphrase stratum and store it under `rel_k2_ece_reduction` / `abs_k2_ece_gain`. H4 therefore measures single-pass RAID DIPPER paraphrase calibration, not unseen recursive $k = 2$ (`OLMo-2`/`Mistral`) trajectories.
4. **Actual H2 Temperature Comparator (`calib_fit`-Only vs. `calib_fit` Union `calib_traj`):** `experiments/phase2/w7_run_analysis.py:857-859` fits `global_tscale` (`p_tscale`) strictly on clean `calib_fit` (`m_cfit`), whereas lines `926-938` fit `platt`, `dirichlet`, `isotonic`, `spline`, `static_qats`, and `dqats` on `m_cfit | m_ctraj` (clean + `Qwen2.5` calibration trajectories). On `mbert_large_clean_fit_s42`, D-QATS's `+21.06%` OOD ECE reduction vs. `global_tscale` (`0.2657 -> 0.2097`) compares across different calibration splits; against same-split shift-blind baselines on `m_cfit | m_ctraj`, D-QATS (`0.2097`) is worse than `spline` (`0.1250`), `isotonic` (`0.1268`), `platt` (`0.1303`), and `dirichlet` (`0.1408`), improving only `2.22%` over `static_qats` (`0.2145`) while adding `+0.0799` clean ID ECE drift (`0.0040 -> 0.0839`).

---

## 3. Archived Correction (`@0bbd5da`) vs. New W7 Rerun Separation

Commit `0bbd5da` patched `P2-F4` and `P2-F7` verdicts in `summary_p2.json` from archived evidence via `recompute_affected_gate_verdicts()` without re-executing the full W7 prediction-tensor pipeline. Three fields differ systematically between the archived record and a fresh W7 rerun:

| Item | Archived Correction at `0bbd5da` (`summary_p2.json`) | New Full `w7_run_analysis.py` Rerun | Impact on Formal Gate Verdict |
| --- | --- | --- | --- |
| P2-F4 paired comparator | `paired_diff_ss_mcp_minus_length_mcp_esl_fpr` is absent; `p_comparator = global_split`, `p_raw = 1.0`, `p_holm = 1.0`, `beats_length_mcp = false` | Computes `paired_diff_ss_mcp_minus_length_mcp_esl_fpr` (`w7_run_analysis.py:1379-1386`) and sets `p_comparator = length_mcp_2505_05084` | None (`P2-F4` remains `kill` via `worst_esl_fpr = 0.9477 > 0.030`) |
| P2-F7 storage snapshot | Freezes commit snapshot `storage_snapshot_commit = 06cf1fa1903f31f473579d9323ae6218b12a782b` (`329,653,637` bytes across `50` files vs `50,000,000` limit) | Measures live `git ls-files` tree (`329,655,797` bytes across `50` files at `0bbd5da`; `320,335,315` bytes in 23 NPZs) and omits `storage_snapshot_commit` | None (`P2-F7` remains `fail` on `exceeds_storage_limit`) |
| P2-F7 test record | Commit `0bbd5da` retrospectively recorded `pytest_returncode = 0` and `pytest_verified = true`. The archive includes no corresponding test log or CI reference. | The CLI reports pytest as unverified. Python callers can pass the return code from an independent run. | P2-F7 fails on storage regardless of the recorded test result. |

---

## 4. Preserved Formal Gate Decisions With Qualifications

| Gate | Formal Status | Formal Reason | Audit Qualification |
| --- | --- | --- | --- |
| `P2-F1` | `pass` | `clean_calibrated_and_paraphrase_degradation_confirmed` | The best eligible clean ECE was `0.003463` on `mbert_large_para_aug_s1337`. The primary run, `mbert_large_clean_fit_s42`, had clean ECE `0.004018` and supplied the paired test and risk estimates. |
| `P2-F2` | `kill` | `pointer_head_architectural_boundary` | Unchanged; canonical seed 42 clean `ECE_db = 0.0527 > 0.05`, while seeds `1337`/`2026` clear `0.05`. |
| `P2-F3` | `kill` | `dqats_kill_criterion_triggered` | Unchanged; `+21.06 pct` ECE cut vs `global_tscale` reflects clean-only `calib_fit` comparator vs `calib_fit U calib_traj` D-QATS. |
| `P2-F4` | `kill` | `ss_mcp_kill_criterion_triggered` | Unchanged; `K = 1` fallback collapses `SS-MCP` to `global_split`; archived `p_comparator = global_split` until a new W7 rerun computes Length-MCP paired bootstrap. |
| `P2-F5` | `fail` | `ps_wcp_below_pass_threshold` | Unchanged; `+18.64 pct` AURC vs Mahalanobis ties `global_split` (`0.00 pct` incremental gain); canonical `mbert_s42` abstentions are `100 pct` empty sets; target density-ratio scoring is in-sample `4/5` folds. |
| `P2-F6` | `kill` | `latency_unjustified_kill` | Unchanged; `p_holm = 0.0050` reflects significant *degradation* (`p_less = 1.0`, `p_greater = 0.0005`); pilot overlapped `eval_vel` (`1k/6k`); paraphrase stratum is single-pass RAID DIPPER proxy rather than recursive `k = 2`. |
| `P2-F7` | `fail` | `engineering_check_failed` | The archived storage snapshot was `329.65 MB` at `06cf1fa`. Subsequent test runs cannot authenticate the original test record. |

**Bootstrap resolution.** With 2,000 resamples, the smallest attainable two-sided p-value was `2/2001` (about 0.0010). P2-F1, P2-F3, P2-F5 and P2-F6 reached that minimum. Holm adjustment across the five tested gates gave all four `10/2001` (about 0.0050). The shared value reflects the resolution of the test. It does not establish equal effects or even a common direction. P2-F4 had both raw and adjusted p-values of 1. P2-F2 and P2-F7 had no p-values.

---

## 5. Offline Verification, Evidence Boundaries & Exact Supported Claims

### How to Verify Archived Data Offline

```bash
# 1. Run read-only archive audit (strict exit-0 check; loads metadata_json only from 23 NPZs)
python3 experiments/phase2/audit_archive_p2.py --format text --strict

# 2. Run focused audit unit & archive-integrity tests
pytest -q tests/phase2/test_archive_audit_p2.py

# 3. Verify summary_p2.json digest matches manifest_p2.json
shasum -a 256 results/phase2/summary_p2.json

# 4. Verify paper/results/README numbers against archived summary_p2.json
python3 experiments/phase2/verify_paper_numbers.py \
  --summary results/phase2/summary_p2.json \
  --docs docs/phase2/RESULTS_P2.md docs/phase2/paper_v2.md README.md
```

### Evidence Boundaries

- **What this audit verifies:** Exact arithmetic and logical consistency of archived `summary_p2.json`, `manifest_p2.json`, `metadata_json` headers across all 23 `.npz` files, and source-code execution paths in `src/parsec/` and `experiments/phase2/`.
- **What this audit does NOT do:** It does not reload or recompute metrics from raw prediction tensors (`logits`, `pca32`, `style_features`), does not run GPU inference or new W7 bootstraps, and does not alter any archived data or gate verdict.

### Exact Supported Claims

1. **Supported:** On `mbert_large_clean_fit_s42` at 100% shift, `global_split`, `ss_mcp_h3a`, `ps_wcp_h3b`, and `ss_wcp_full` tie identically at `AURC = 0.190113` (`+18.64%` vs. Mahalanobis, `0.00%` vs. `global_split`); all canonical `mbert_large_clean_fit_s42` H3b abstentions across the four non-length variants are empty sets ($p_2 = 0$).
2. **Supported:** Style-Mondrian clustering fell back to $K = 1$ in `152/152` guarded fits across all `19/19` archived runs, making `SS-MCP` identical to `global_split` and `SS-WCP` identical to `PS-WCP`.
3. **Supported:** H4's `p_holm = 0.0050` rejection in `gate_family` comes from a two-sided test in the *degradation* direction (`+0.0069` ECE, `p_less = 1.0`), and H4's source pipeline reused `1,000` `eval_vel` docs for pilot selection and evaluated single-pass RAID DIPPER paraphrases under the `k = 2` ECE field names.
4. **Supported:** Density-ratio target scoring in `w7_run_analysis.py` + `shift_conformal.py` scores target points with models trained on 4/5 of those same target points (transductive, not held-out), and H2's `global_tscale` comparator was fitted on clean `calib_fit` only rather than `calib_fit` $\cup$ `calib_traj`.
5. **Not supported (do not claim):** Held-out target density-ratio performance; incremental AURC benefit of `SS-WCP` over `global_split`; ambiguous `{0, 1}` set widening as the mechanism of canonical `mbert_s42` H3b abstention; unseen recursive $k = 2$ evaluation or strict pilot-eval separation in H4; or parity between archived `@0bbd5da` gate evidence fields and a fresh full W7 rerun.
