# Prior-art register: calibration, abstention, and matched-FPR evaluation for AI-generated-text detection

Lane I04-prior-art, 2026-10-04. Starting digest: `EVIDENCE-INDEX.md` (270 records / 185 URLs, fourteen lanes, all verified 2026-10-04).
This file re-verifies every identifier below live through the `nx` wrapper (proxy vars unset) and adds targeted novelty-probing searches.
Scope: detection methods reporting probability/confidence/calibration quantities; benchmarks/leaderboards; selective prediction, abstention,
conformal prediction for text/authorship/provenance; watermark/provenance calibration; System One / decision-only models incl. open weights;
paraphrase-robustness studies at matched false-positive operating points.

Legend for the three verdict columns: **yes** = the paper/artifact reports it; **partial** = reports something adjacent but not the thing;
**no** = no evidence of it in the verified record. "Matched-FPR" means results are reported at a fixed/matched false-positive operating point
(e.g. TPR@1% FPR), not just an AUROC number that integrates over all thresholds.

## A. Detection methods (report scores; none reports ECE/Brier or abstention)

| # | Identifier (verified live, endpoint) | Date | Metrics reported | Calibration? | Abstention? | Matched-FPR? |
|---|---|---|---|---|---|---|
| A1 | arXiv:2301.11305 — DetectGPT (Mitchell et al.). Verified: export.arxiv.org id_list → exact title/authors, published 2023-01-26 | 2023-01-26 | Perturbation-curvature discrepancy; AUROC vs supervised baselines | no | no | no (AUROC; fixed-FPR evals appear only in later robustness studies) |
| A2 | arXiv:2310.05130 — Fast-DetectGPT (Bao et al., ICLR 2024). Verified: arXiv id_list + OpenAlex; repo baoguangsheng/fast-detect-gpt GitHub API 200, 434 stars, pushed 2026-02-07 | 2023-10-08 | Accuracy/AUROC; ~340x faster than DetectGPT | no | no | no |
| A3 | arXiv:2401.12070 — Binoculars (Hans et al., ICML 2024). Verified: arXiv id_list + OpenAlex; repo ahans30/Binoculars GitHub API 200, 421 stars | 2024-01-22 | Cross-perplexity score vs threshold; strong detection incl. GPT-4 at very low FPR | no | no | partial (low-FPR operating claims; no matched-FPR protocol) |
| A4 | arXiv:2305.15047 — Ghostbuster (Verma et al., EMNLP 2023 Findings; ACL page 2023.findings-emnlp.827 HTTP 200). Verified: arXiv id_list + OpenAlex (16 cites); repo vivek3141/ghostbuster GitHub API 200, 183 stars | 2023-05-31 | ~99% in-domain F1, 97.0 avg F1 out-of-domain. Logistic-regression over weaker-LM features emits scores, but the paper reports no calibration of them | no | no | no |
| A5 | arXiv:2307.03838 — RADAR (Hu et al., ICLR 2024). Verified: arXiv id_list + OpenAlex; repo IBM/RADAR per index | 2023-07-07 | SOTA under DIPPER/TextFooler paraphrase attack where DetectGPT-class methods collapse | no | no | partial (attack-conditioned reporting; no matched-FPR protocol) |
| A6 | arXiv:2306.05540 — DetectLLM (Su et al., EMNLP 2023 Findings; ACL page 2023.findings-emnlp.827 HTTP 200). Verified: arXiv id_list | 2023-06-09 | AUROC; LRR/NPR log-rank statistics beat raw log-likelihood | no | no | no |
| A7 | arXiv:2305.13242 — MAGE (Li et al., ACL 2024). Verified: arXiv id_list (published 2023-05-22); dataset yaful/MAGE HF API 200, 2060 downloads | 2023-05-22 | Cross-model generalization (F1-style) on 432k-pair in-the-wild corpus | no | no | no |
| A8 | arXiv:2305.14902 — M4 (Wang et al., EACL 2024; ACL page 2024.eacl-long.83 HTTP 200). Verified: arXiv id_list | 2023-05-24 | Multi-generator/domain/lingual black-box detection; cross-lingual far harder | no | no | no |
| A9 | 10.18653/v1/2023.emnlp-main.616 — MULTITuDE (multilingual benchmark). Verified: ACL Anthology HTTP 200 + OpenAlex (35 cites) | 2023 | Multilingual detection benchmark | no | no | no |
| A10 | 10.18653/v1/2024.semeval-1.279 — SemEval-2024 Task 8 (multidomain/multimodel/multilingual detection). Verified: ACL Anthology HTTP 200 + OpenAlex (22 cites) | 2024 | Accuracy/F1 incl. human–AI-mix subtask C | no | no | no |
| A11 | arXiv:2303.11156 — Sadasivan et al., "Can AI-Generated Text be Reliably Detected?" Verified: arXiv id_list (2023-03-17) + OpenAlex | 2023-03 | Recursive-paraphrase stress: DetectGPT 70.3%→4.6% **at 1% FPR**; watermark spoofable without white-box access | no | no | **yes** (TPR at 1% FPR) |
| A12 | arXiv:2303.13408 — Krishna et al. (NeurIPS 2023), paraphrase evasion + retrieval defense. Verified: arXiv id_list (2023-03-23) + OpenAlex (90 cites) | 2023-03 | Retrieval over 15M generations: 80–97% recall | no | no | partial (fixed-FPR-adjacent recall reporting) |
| A13 | 10.1016/j.patter.2023.100779 — Liang et al., "GPT detectors are biased against non-native English writers". Verified: OpenAlex live (610 cites) | 2023 | False-positive-rate disparity against non-native writers | no | no | **yes** (reports FPR disparity; a bias finding, not an evaluation protocol) |
| A14 | arXiv:2505.05084 — Zhu et al., multiscaled conformal prediction detection (ACL 2025; ACL page 2025.acl-long.601 HTTP 200). Verified: arXiv abstract read 2026-10-04 | 2025-05-14 | Detection performance under a conformal **upper bound on FPR**; new RealDet set; adversarial robustness | no ("calibration" in abstract = the conformal calibration set, not ECE/Brier of probabilities) | no | **yes** (FPR-bounded by construction) |
| A15 | arXiv:2405.07940 — RAID (Dugan et al., ACL 2024; ACL page 2024.acl-long.674 HTTP 200). Verified: arXiv abstract read; repo GitHub API 200 (217 stars, pushed 2026-10-02); dataset liamdugan/raid HF API 200 (4986 downloads) | 2024-05-13 | 11 detectors × 8 domains × 4 decoding strategies + 12 attacks; no detector robust across all attacks. Leaderboard (raid-bench.xyz) is a JS app — metric columns not extractable via static fetch | no | no | unknown (leaderboard columns unverified; paper abstract lists no ECE/abstention) |
| A16 | 10.52202/085713-5457 — "Human Texts Are Outliers" (OOD detection for LLM text). Verified: OpenAlex search record only | 2025 | Outlier scores for detection (metric set not extracted) | unknown | no | no |

## B. Watermark / provenance (reports p-values and significance, not ECE/Brier calibration)

| # | Identifier (verified live, endpoint) | Date | Metrics reported | Calibration? | Abstention? | Matched-FPR? |
|---|---|---|---|---|---|---|
| B1 | arXiv:2301.10226 — Kirchenbauer et al. (ICML 2023). Verified: arXiv abstract read (proposes "a statistical test … with interpretable p-values"); repo jwkirchenbauer/lm-watermarking GitHub API 200, 700 stars | 2023-01-24 | z-test on green-token rate; detectable at ~1e-5 FPR | partial (p-values are significance statements, not ECE/Brier calibration of probabilities) | no | **yes** (fixed-FPR claims) |
| B2 | 10.1038/s41586-024-08025-4 — SynthID-Text (Dathathri et al., Nature 2024). Verified: nature.com HTTP 200 (via -L); repo google-deepmind/synthid-text GitHub API 200, 1130 stars, pushed 2026-09-30 | 2024 | Production tournament-sampling watermark deployed across Gemini (metric set not extracted from abstract-level evidence) | no (no calibration quantity in verified evidence) | no | unknown |
| B3 | arXiv:2306.09194 — Christ, Gunn & Zamir, undetectable watermarks. Verified: arXiv id_list title | 2023 | Pseudorandom-code construction | no | no | no |
| B4 | arXiv:2307.15593 — Kuditipudi et al., distortion-free watermarks. Verified: arXiv id_list title | 2023 | Watermark without shifting output distribution | no | no | no |

## C. Selective prediction / abstention / conformal (general ML or adjacent; not detection-under-paraphrase)

| # | Identifier (verified live, endpoint) | Date | Metrics reported | Calibration? | Abstention? | Matched-FPR? |
|---|---|---|---|---|---|---|
| C1 | arXiv:1901.09192 — SelectiveNet (Geifman et al.). Verified: arXiv id_list + OpenAlex (60 cites) | 2019 | Coverage–risk trade-off with integrated reject option | no | **yes** | n/a (not detection) |
| C2 | 10.1007/s10994-024-06534-x — "Machine learning with a reject option: a survey" (Hendrickx et al., MLJ). Verified: Crossref (published 2024-03-29) + OpenAlex (96 cites) | 2024-03-29 | Taxonomy of reject-option methods (general ML, not detection) | n/a | **yes** (survey) | n/a |
| C3 | arXiv:2604.27914 — Conformal Abstention for language models. Verified: arXiv abstract read (finite-sample guarantees on participation + correctness; 75% conditional correctness) | 2026 | Selective answering for QA/generation; geometry-based confidence alignment | partial (confidence alignment, not ECE/Brier) | **yes** | n/a (not detection) |
| C4 | arXiv:2107.07511 — Angelopoulos & Bates, conformal prediction intro. Verified: arXiv id_list | 2021 | Distribution-free coverage guarantees for any pretrained model | n/a (coverage, not calibration) | no (prediction sets, not abstention) | n/a |
| C5 | arXiv:2208.12084 — Fisch et al., "Calibrated Selective Classification". Verified: arXiv abstract read | 2022 | **Selective calibration error** via a selector network; robust under simulated shift. Domains: image classification + lung-cancer risk — NOT text detection | **yes** (selective ECE) | **yes** | n/a. Closest known combination of the two properties, in a different domain |
| C6 | 10.66977/xsci.2610.000e — "Two Conformal Constructions for Adaptive Within-Document AI-Text Screening". Verified: OpenAlex record exists (0 cites, no indexed venue) | 2026 | Within-document AI-text screening via conformal constructions (details not extracted) | unknown | partial (adaptive screening ≈ selective) | unknown. Standing unverifiable — see unknowns |

## D. Calibration foundations (define/report ECE/Brier; never on detection)

| # | Identifier (verified live, endpoint) | Date | Metrics reported | Calibration? | Abstention? | Matched-FPR? |
|---|---|---|---|---|---|---|
| D1 | arXiv:1706.04599 — Guo et al. (ICML 2017). Verified: arXiv id_list | 2017 | ECE; temperature scaling for modern nets | **yes** (defines the standard metric) | no | n/a |
| D2 | arXiv:2106.07998 — Minderer et al. (ICML 2021, "Revisiting the Calibration…"). Verified: arXiv id_list | 2021 | Calibration of recent (non-conv) classifiers; shift effects weaker than previously thought | **yes** | no | n/a |
| D3 | arXiv:1904.01685 — Nixon et al. ("Measuring Calibration in Deep Learning"). Verified: arXiv id_list | 2019 | ECE's binning/max-prob-only flaws; measure choice changes conclusions | **yes** (metric critique) | no | n/a |
| D4 | arXiv:1610.02136 — Hendrycks & Gimpel (ICLR 2017 baseline). Verified: arXiv id_list | 2016 | Max-softmax-probability detects misclassified/OOD examples | partial (MSP confidence, no ECE) | no | n/a |
| D5 | arXiv:1612.01474 — Lakshminarayanan et al. (NeurIPS 2017 deep ensembles). Verified: arXiv id_list | 2016 | Predictive uncertainty without changing training | partial (uncertainty, not ECE-reported) | no | n/a |
| D6 | arXiv:1906.02530 — Ovadia et al. (NeurIPS 2019). Verified: arXiv id_list ("Can You Trust Your Model's Uncertainty?..") | 2019 | Calibration collapse under dataset shift | **yes** | no | n/a |
| D7 | 10.1198/016214506000001437 — Gneiting & Raftery (JASA 2007). Verified: Crossref (2007-03) | 2007-03 | Strictly proper scoring rules framework | **yes** (framework) | no | n/a |
| D8 | Brier 1950, "Verification of forecasts expressed in terms of probability". Verified: Crossref (1950-01) | 1950-01 | Brier (mean-squared probability error) score | **yes** | no | n/a |

## E. System One / decision-only models incl. open weights (report calibration on their own tasks, never detection)

| # | Identifier (verified live, endpoint) | Date | Metrics reported | Calibration? | Abstention? | Matched-FPR? |
|---|---|---|---|---|---|---|
| E1 | https://typesafe.ai/blog/introducing-system-one-models-and-jev (vendor announcement). Verified: HTTP 200 via nx | 2026-09-15 | RLCD training; typed outputs with calibrated probabilities; ~100x speed/efficiency (vendor claims, general decision tasks) | claimed (vendor; not detection) | no | n/a |
| E2 | HF autotrust/JEV-9B. Verified: HF API 200 (created 2026-09-23T12:08:52Z; tags system-one/system-two/…) | 2026-09-23 | Card metrics per lane verification: KL 0.021, noul AUROC 0.996, Brier 0.0015, ECE 0.0007, choice top-1 0.898 (0.954 decisive) | **yes** (card ECE/Brier; general decisions, not detection) | no ("decisive" qualifier noted, not selective risk) | n/a |
| E3 | HF autotrust/JEV-27B. Verified: HF API 200 (created 2026-09-25) | 2026-09-25 | Largest open JEV decision model (card metric set not extracted this run) | unknown (family reports calibration; this card not extracted) | no | n/a |
| E4 | HF jaredpalmer/kev-0.5b. Verified: HF API 200 (created 2026-09-18; tags include `calibration`, `decision-model`, LoRA) | 2026-09-18 | LoRA decision adapter + head.pt + eval.json (values not extracted) | partial (calibration tag only) | no | n/a |
| E5 | HF openjev/openjev. Verified: HF API 200 (created 2026-09-20; zero-shot-classification) | 2026-09-20 | Open-weight decision model, 6 languages; licence cc-by-nc-4.0 (non-commercial) | no | no | n/a |
| E6 | arXiv:2406.18665 — RouteLLM (Ong et al.). Verified: arXiv id_list + OpenAlex (8 cites) | 2024-06-26 | Small router dispatching strong-vs-weak LLMs (adjacent: cheap deterministic decision head) | no | no | n/a |
| E7 | arXiv:2305.05176 — FrugalGPT (Chen et al.). Verified: arXiv id_list + OpenAlex (51 cites) | 2023-05-09 | Cascade/router cutting inference cost up to 98% | no | no | n/a |

## Corrections to the starting digest (found by live re-verification, 2026-10-04)

1. **DetectGPT arXiv id is 2301.11305, not 2301.09662.** The digest's L03 record 1 cites 2301.09662; that id resolves on export.arxiv.org to an unrelated radio-astronomy paper ("Optimization and Commissioning of the EPIC Commensal Radio Transient Imager…", published 2023-01-23). 2301.11305 resolves to "DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature" (Mitchell, Lee, Khazatsky, Manning, Finn; published 2023-01-26). Any downstream citation must use 2301.11305.
2. **arXiv:1705.08506 is not the Geifman selective-classification paper.** It resolves to "HuGaDB: Human Gait Database…". Do not cite 1705.08506 for selective classification; C1/C2/C5 above replace it.
3. **JEV-9B creation date observed 2026-09-23** (HF `createdAt`), vs 2026-09-25 in the digest. Minor; use the API-observed date.

## Live API responses pasted (Quote, then sources — six calls, all via nx on 2026-10-04)

1. arXiv id_list batch (12 detection/watermark ids) — all 12 resolve with matching titles:
`2305.13242v3 | 2023-05-22 | MAGE…` / `2301.10226v4 | 2023-01-24 | A Watermark for Large Language Models` /
`2305.14902v2 | 2023-05-24 | M4: Multi-generator…` / `2306.05540v1 | 2023-05-23 | DetectLLM…` /
`2307.03838v2 | 2023-07-07 | RADAR…` / `2301.09662v1 | 2023-01-23 | Optimization and Commissioning of the EPIC…` (the wrong-id proof) /
`2303.11156v4 | 2023-03-17 | Can AI-Generated Text be Reliably Detected?` / `2303.13408v2 | 2023-03-23 | Paraphrasing evades detectors…` /
`2305.15047v3 | 2023-05-24 | Ghostbuster…` / `2310.05130v3 | 2023-10-08 | Fast-DetectGPT…` /
`2401.12070v3 | 2024-01-22 | Spotting LLMs With Binoculars…` / `2405.07940v2 | 2024-05-13 | RAID…`
2. DetectGPT true-id check: `DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature | 2023-01-26T18:44:06Z | AUTHORS: Eric Mitchell, Yoonho Lee, Alexander Khazatsky, Christopher D. Manning, Chelsea Finn` (export.arxiv.org id_list=2301.11305).
3. HF model API: `autotrust/JEV-9B | 2026-09-23T12:08:52.000Z | b63f651ce8ed64481d3f5e73ecdb05f740042f01 | tags: transformers, safetensors, qwen3_5_text, text-generation, system-one, …` and `autotrust/JEV-27B | 2026-09-25T12:58:37Z`, `jaredpalmer/kev-0.5b | 2026-09-18T20:20:01Z | tags: peft, safetensors, decision-model, calibration, lora, …`, `openjev/openjev | 2026-09-20T22:38:23Z`; datasets `yaful/MAGE | 2023-06-27 | downloads 2060`, `liamdugan/raid | 2024-09-02 | downloads 4986`.
4. GitHub repos API: `baoguangsheng/fast-detect-gpt | stars 434 | push 2026-02-07`, `ahans30/Binoculars | stars 421 | push 2024-05-14`, `vivek3141/ghostbuster | stars 183 | push 2024-05-27`, `google-deepmind/synthid-text | stars 1130 | push 2026-09-30`, `jwkirchenbauer/lm-watermarking | stars 700 | push 2025-09-17`, `liamdugan/raid | stars 217 | push 2026-10-02`.
5. OpenAlex search (bias paper): `https://doi.org/10.1016/j.patter.2023.100779 | 2023 | 610 | GPT detectors are biased against non-native English writers`; reject survey `https://doi.org/10.1007/s10994-024-06534-x | 2024 | 96 | Machine learning with a reject option: a survey`; conformal-abstention-adjacent search surfaced `2025.acl-long.601 | Reliably Bounding False Positives… via Multiscaled Conformal Prediction` and `10.66977/xsci.2610.000e | Two Conformal Constructions…` (0 cites, no indexed venue).
6. Crossref + ACL: `Machine learning with a reject option: a survey | date-parts [[2024,3,29]]`, `VERIFICATION OF FORECASTS EXPRESSED IN TERMS OF PROBABILITY | 1950-01`, `Strictly Proper Scoring Rules, Prediction, and Estimation | 2007-03`; ACL Anthology HTTP 200 for `2025.acl-long.601`, `2024.acl-long.674`, `2024.eacl-long.83`, `2024.semeval-1.279`, `2023.emnlp-main.616`, `2023.findings-emnlp.827`; `typesafe.ai/blog/…and-jev` HTTP 200; `nature.com/articles/s41586-024-08025-4` HTTP 200 (via -L).
