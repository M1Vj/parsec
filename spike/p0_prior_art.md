# Spike 3 — prior art: calibration / abstention metrics for MGT detection

Searched live 2026-10-04 via the `nx` wrapper (proxy bypass; plain-HTTP arXiv
returns empty — HTTPS required). Every query below ran against
`https://export.arxiv.org/api/query` or `https://api.github.com/search/...`.

## Exact queries run

1. `all:calibration AND all:machine-generated AND all:text AND all:detection`
   (10 hits, sorted newest) → surfaced 2602.08031, 2608.28009, 2606.14060.
2. `all:selective AND all:prediction AND all:detection AND all:text` (10 hits).
3. `all:abstention AND all:machine-generated AND all:text AND all:detection`
   (2 hits) → 2606.14060 re-surfaced.
4. `id_list=2606.14060,2602.08031` (abstracts).
5. `id_list=2505.05084` (abstract).
6. `all:"expected calibration error" AND all:"generated text" AND all:detection`
   (1 hit: 2410.12600, unrelated — evidence-pollution for social-text detection).
7. `all:conformal AND all:machine-generated AND all:text AND all:detection`
   (10 hits) → 2505.05084 re-surfaced.
8. GitHub code search `calibration machine-generated text detection`
   (1 hit: Daftstone/MRF_Calibration).

## What exists (with URLs)

- **Score calibration under attack exists.** "Beyond Raw Detection Scores:
  Markov-Informed Calibration for Boosting Machine-Generated Text Detection"
  (2026-02-08). WHERE: https://arxiv.org/abs/2602.08031.
  CLAIM: Markov-random-field score calibration over neighbouring context scores,
  tested cross-LLM and under paraphrasing attacks; code at
  https://github.com/tmlr-group/MRF_Calibration (MIT mirror
  https://github.com/Daftstone/MRF_Calibration).
  NOTE: this calibrates *scores*, not probabilistic ECE/Brier, and has no
  abstention channel.
- **Calibrated probabilities + abstention under paraphrase exist in one GP
  paper.** "Non-Parametric Machine Text Detection via Multi-View Gaussian
  Processes" (2026-06-12). WHERE: https://arxiv.org/abs/2606.14060.
  CLAIM (abstract): multi-view GP detector reporting calibrated probabilities
  and principled abstention on OOD inputs, motivated by paraphrase / style
  transfer degrading accuracy. This is the closest published point to the
  PARSEC thesis.
- **FPR-bounded detection exists.** "Reliably Bounding False Positives ...
  via Multiscaled Conformal Prediction" (2025-05-08).
  WHERE: https://arxiv.org/abs/2505.05084.
  CLAIM: conformal framework constraining the FPR upper bound, plus RealDet
  dataset; reports robustness against adversarial attacks. No ECE/Brier or
  abstention-rate-at-matched-FPR comparison.

## Verdict for PARSEC

The narrow compositional claim — ECE + Brier + selective risk + abstention
rate **at matched FPR**, measured under paraphrase stress, on an open corpus,
with an open System-One-style head — does not appear as a combined protocol in
any record above. Each *component* exists somewhere (score calibration:
2602.08031; calibrated abstention: 2606.14060; FPR bounding: 2505.05084).
PARSEC must cite all three as the immediate neighbours and differentiate on
the combination + matched-FPR selective-risk comparison. "First ever" in any
universal sense is NOT supported and must not be claimed.

## Explicitly unchecked (could not rule out)

- Full texts / result tables of the three papers above (abstracts only; no
  ECE/Brier/selective-risk numbers extracted).
- Whether 2606.14060 reports ECE under paraphrase (would directly shrink the
  novelty gap) — needs PDF read.
- Semantic Scholar (429 without API key) and OpenAlex were not queried.
- Non-English venues, 2026-10 papers after 2026-10-04, and closed Q3–Q4
  industry reports.
