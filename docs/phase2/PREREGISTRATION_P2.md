# PARSEC Phase 2 (v2) — Pre-Registered Experimental Protocol

- **Protocol Version:** `2.0` (Round 2 Council-Hardened — locked `2026-12-04` prior to Phase 2 GPU training/evaluation)
- **Canonical Config:** [`configs/phase2/phase2_spec.yaml`](../../configs/phase2/phase2_spec.yaml)
- **Phase 1 Preservation Guarantee:** Zero Phase 1 frozen artifacts (`PREREGISTRATION.md`, `docs/RESULTS.md`, `results/` v1, `configs/*.yaml` v1, legacy replay guards, and all `981 + 26` Phase 1 unit/property tests) are modified. All Phase 2 outputs live strictly under `configs/phase2/`, `docs/phase2/`, `experiments/phase2/`, `results/phase2/`, and `tests/phase2/`.

---

## 1. Unified 4-Pillar Architecture (`PARSEC-v2`)

Phase 2 tests one sequentially composed shift-aware abstention stack with exact nested causal ablations:

1. **Pillar 1 (H1 — Scale Replication & Authentic `kev_fitted`):**
   - **H1a:** `answerdotai/ModernBERT-large` (395M, 8k RoPE, `max_length=1024`, dynamic length bucketing, `clean_fit` ×3 + `para_aug` ×3) and `microsoft/deberta-v3-large` (435M, `max_length=512`, `clean_fit` ×3 + `para_aug` ×1).
   - **H1b:** Authentic `jaredpalmer/kev-0.8b` (`DecisionModel` + Bilinear `PointerHead(1024, 256)` + LoRA `r=16, alpha=32` on all 12 attention/MLP/DeltaNet projections on `Qwen/Qwen3.5-0.8B-Base`), warm-started and fitted with batched in-process `forward_batch(temperature=1.0)` archiving raw pre-temperature logits `z_machine - z_human`.
2. **Pillar 2 (H2 — Bidirectional Multi-Dose Survival & D-QATS):**
   - Paired full-document recursive paraphrase trajectories ($k = 0, 1, 2, 3, 4$) for both AI evasion and human authorship obfuscation.
   - Disjoint root splits: `calib_traj` (600 roots from `calib_fit`, paraphrased by `Qwen/Qwen2.5-7B-Instruct`) vs. `eval_traj` (1,400 roots from `eval`, paraphrased by unseen `allenai/OLMo-2-1124-7B-Instruct` [`<=1500` tok input guard] and `mistralai/Mistral-7B-Instruct-v0.3`, with `BAAI/bge-base-en-v1.5` cosine similarity logged per step).
   - **D-QATS:** Pure-NumPy $\ell_2$-regularized cross-paraphraser dose regressor $\hat{d}(x)$ (using only `DivEye` surprisal-rhythm, token-entropy smoothness, and backbone logit margin) + quantile-adaptive log-temperature scaling fitted strictly on `calib_fit` + `calib_traj`.
3. **Pillar 3 (H3 — Unified Style-Stratified Mondrian + Cross-Fitted Weighted Conformal `SS-WCP`):**
   - Strictly disjoint two-stage calibration: structural fitting (standardized K-means++ style clustering over $K \in \{4, 6\}$ with `min_human_stratum_size >= 250` on `calib_conf`, plus 5-fold cross-fitted convex Newton-IRLS density-ratio weighting clipped at $w_{\max}=10$) runs strictly on **`calib_fit`**; conformal quantiles run strictly on frozen **`calib_conf`** with exact Tibshirani (`1904.06019`) point-mass $+\infty$ unbounded guard (`{"tau": null, "tau_unbounded": true}`).
   - Five nested causal ablations: (i) Global clean split conformal ($K=1, \hat{w}\equiv 1$); (ii) Zhu et al. (`2505.05084`) / `2611.10901` 1D length-binned MCP; (iii) H3a `SS-MCP` ($K \in \{4,6\}$ style, $\hat{w}\equiv 1$, human-conditional $\alpha=0.01$); (iv) H3b `PS-WCP` ($K=1, \hat{w}(x)$, $\alpha=0.10$ audited on **100% pure, 30%-mixed, and 10%-mixed** contamination streams + Barber `2202.13415` TV bound); (v) Full Composed `SS-WCP` fed by D-QATS probabilities.
4. **Pillar 4 (H4 — Early-Kill Gated Manifold Contraction Velocity):**
   - $M = 4$ micro-paraphrases via `Qwen/Qwen3-4B` vLLM extracting logit velocity $v(x)$, trajectory variance $\sigma^2_T(x)$, and perplexity contraction $\Delta\text{PPL}(x)$ on disjoint `calib_vel` (2,000 docs from `calib_fit`) $\to$ `eval_vel` (6,000 docs).
   - **Early-Kill Pilot Gate (Burst 1):** Locked 1,000-doc pilot (500 ESL vs. 500 AI/paraphrase); immediately abort Bursts 2–5 if separability `AUROC < 0.60`.

---

## 2. Master `source_id`-Disjoint Data Spine & P0-1 Human Budget

RAID `train.csv` (`liamdugan/raid`, rev `865cac74188466cb0c3b7574a10204007b57a459`) contains `~13,371` unique human documents (`source_id`s) across 8 domains with exactly 1 clean (`attack=="none"`) human row per `source_id`. To guarantee zero leakage AND prevent `alpha=0.01` Mondrian `tau = +inf` starvation on `calib_conf`, every `source_id` is deterministically hashed (seed `20261204`) into 4 strictly disjoint buckets BEFORE row selection:

| Bucket | `source_id` Fraction | Unique Clean Human `source_id`s | Controlled Clean Class Ratio & Loss Policy | Role |
|---|---:|---:|---|---|
| `fit` | `37.5%` | `~5,014` | All clean human + `2:1` balanced 7-Train AI (`~15k` clean rows), inverse-frequency `CrossEntropyLoss` weighting | Backbone training (`clean_fit` / `+2k Qwen2.5` `para_aug`) |
| `calib_fit` | `15.0%` | `~2,005` | All clean human + `2:1` 7-Train AI (`~6k` rows) | Style clustering, $K$ selection, D-QATS, 5-fold cross-fitted Newton-IRLS $\hat{w}$, `calib_traj` (600), `calib_vel` (2k) |
| `calib_conf` | `22.5%` | `~3,008` | All clean human + `2:1` 7-Train AI (`~9k` rows) | **Frozen** conformal quantiles ONLY (`K in {4,6}` with `min_human_stratum_size >= 250` $\Rightarrow 1/(n_{k,\text{human}}+1) \le 0.004 \ll 0.01$) |
| `eval` | `25.0%` | `~3,343` | Stratified across 8 domains, 12 attacks, 7 ID vs. 4 OOD generators (`n_neg >= 2,000` in clean, paraphrase, and non-paraphrase primary strata) | Evaluation, `eval_traj` (1,400), `eval_vel` (6k) |

- **Balanced 7-vs-4 Generator Split:** Train (4 Chat + 3 Base): `chatgpt, llama-chat, mpt-chat, cohere-chat` + `gpt2, mpt, cohere`. Strictly held-out OOD (2 Chat + 2 Base, Mistral family-disjoint): `gpt4, mistral-chat` + `gpt3, mistral`.
- **Open ESL & Native Controls:** BEA-2019 `wi+locness_v2.1.bea19.tar.gz` essay-level JSONL (`{A,B,C}.{train,dev}.json` + `N.dev.json`, reverse-offset edits explicitly skipping `replacement=null` detection-only spans), `scrosseye/ELLIPSE-Corpus` (6,482 ELL essays with 6 analytic scores), `nlpatunt/D_persuade_2` (4,000 native US student `ell_status=="No"` + 1,000 ELL `"Yes"`), and `yaful/MAGE` (10,000 balanced OOD eval rows).
- **Unicode Normalization Policy (`arXiv:2610.00883` Guard):** Training (`fit`) NEVER applies Unicode normalization (avoiding the 35.4% duplicate-sibling collapse reported by `DeBERTa-ConPara`). Evaluation reports **both raw AND inference-normalized (NFKC + zero-width stripped)** metrics separately on `homoglyph` and `zero_width_space` attacks (`split_name == "eval_unicode_norm"`).
- **External Reference Contamination Guard:** `desklib/ai-text-detector-v1.01` is trained on RAID and is strictly barred from RAID OOD claims (evaluated OOD only on unseen paraphrasers, ESL corpora, and MAGE). `TrustSafeAI/RADAR-Vicuna-7B` enforces the inverted-label fix (`P(AI) = softmax(logits, -1)[:, 0]`).
- **Isolated Colab Environments (P1-2):** `env_train` (`transformers>=5.17,<6`, `peft>=0.21`, `torchao>=0.18`, `protobuf>=7.36.1`, `sentencepiece`) for W3/W4/W5 is strictly isolated from `env_vllm` (`vllm`) for W2/W6.

---

## 3. Confirmatory Statistical Protocol & Falsification Gates (`P2-F1`–`P2-F7`)

- **Seeds & Resampling:** Data split seed `20261204`; model seeds `{42, 1337, 2026}`; `source_id`-clustered & paired bootstrap (`n_resamples = 2000`, `alpha = 0.05`, `seed = 0`); equal-width `B = 15` bins for `ECE_db` and Murphy Brier decomposition (`<= 1e-9` identity); **Holm-Bonferroni FWER ($\alpha_{\text{FWER}} = 0.05$)** across confirmatory gates; transferred clean-`calib_conf` threshold $\tau_{\text{cal}}$ reported alongside oracle `eval` threshold at `target_fpr = 0.01` (primary) and `0.05` (secondary).
- **Native-Academic Negative Control:** `PERSUADE 2.0` native (`ell_status=="No"`), `LOCNESS` (`N.dev`), and clean RAID `abstracts`/`poetry` must satisfy `abstention <= 12%` and `FPR <= 0.015`.

| Gate | Criterion | Pass Condition | Kill / Failure Action |
|---|---|---|---|
| **P2-F1** | H1a Scale Replication | Clean backbone `ECE_db <= 0.05` (`n_neg >= 2,000`) & clean `ModernBERT-large` degrades in `ECE_db`/transferred-1%-FPR risk under unseen paraphrase ($p_{\text{Holm}} < 0.05$) | Report scaling sufficiency if clean backbone holds `ECE_db <= 0.06` & `risk@1%FPR <= 0.08` without defense |
| **P2-F2** | H1b Authentic `kev_fitted` | Clean `AUROC >= 0.92`, `ECE_db <= 0.05`, OOD generator `TPR@1%FPR` within `5pp` of `ModernBERT-large` | Kill H1b; report `PointerHead` architectural boundary |
| **P2-F3** | H2 D-QATS | `>= 30%` rel `ECE_db`/Brier cut vs global T-scaling, `>= 10%` rel `ECE_db` cut vs static QATS, `risk@cov0.8 < risk@cov1.0` on unseen $k=1,2$ ($p_{\text{Holm}} < 0.05$), clean `ECE_db` drift `<= 0.015`, dose Spearman $\rho \ge 0.30$ | Kill H2; report static-vs-dose invariance boundary |
| **P2-F4** | H3a `SS-MCP` ESL Fairness | Worst-group ESL-vs-Native FPR gap cut `>= 50%` rel, beats 1D length MCP ($p_{\text{Holm}} < 0.05$), worst ESL FPR `<= 0.025`, clean AI TPR loss `<= 10pp`, Negative Control abstention `<= 12%` & FPR `<= 0.015` | Kill H3a; report ESL-vs-AI separability wall |
| **P2-F5** | H3b `PS-WCP` / `SS-WCP` | Coverage in `[0.87, 0.95]` ($\alpha=0.10$) on unseen $k=1$ across 100%, 30%-mixed, and 10%-mixed streams, Kish $n_{\text{eff}}/n_{\text{conf}} \ge 0.15$, `>= 15%` lower AURC vs Mahalanobis ($p_{\text{Holm}} < 0.05$) | Kill H3b; explicitly document $k \ge 2$ covariate-to-concept shift boundary |
| **P2-F6** | H4 Manifold Contraction | Burst-1 pilot `AUROC >= 0.60`; cuts ESL FPR `>= 35%` rel & $k=2$ `ECE_db` `>= 25%` rel over static H2+H3 ($p_{\text{Holm}} < 0.05$) | Abort after Burst 1 (saving 36 CU) or kill H4 as latency-unjustified |
| **P2-F7** | Engineering & Phase 1 Preservation | Zero mutations to frozen Phase 1 files; `pytest` exit `0` (`981` + all P2 tests); `src/parsec/` pure-NumPy; raw embeddings git-ignored (`results/phase2/` `< 50 MB`) | Blocking merge gate |
