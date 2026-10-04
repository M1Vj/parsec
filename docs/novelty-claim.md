# Novelty claim (narrowest statement the register supports)

Status: draft pending root/critic review, 2026-10-04 (lane I04-prior-art). Evidence: `docs/prior-art.md` (37 entries, all identifiers live-verified 2026-10-04).

## The claim (one sentence)

**No published work reports, for machine-generated-text detection, expected calibration error and Brier score together with selective-risk/coverage abstention metrics at a matched false-positive operating point under paraphrase stress, on an open corpus with an open abstaining decision head.**

## Evidence per clause

- *"No published detection method reports ECE/Brier."* Detection methods A1–A10, A15–A16 report AUROC, accuracy, F1, recall, or outlier scores; none reports ECE or Brier. Ghostbuster (A4) emits classifier scores but reports only F1. Watermark detectors report p-values/z-tests (B1), which are significance statements, not probability calibration. The only ECE/Brier numbers anywhere near detection are on general decision heads' own tasks (JEV-9B card, E2), not on detection.
- *"…together with selective-risk/coverage abstention metrics…"* Abstention machinery exists only outside detection: SelectiveNet (C1), the reject-option survey (C2), conformal abstention for QA/generation (C3). The single closest combination of calibration + abstention anywhere is Fisch et al.'s selective-calibration framework (C5) — on image classification and lung-cancer risk assessment, not text, not detection, not under paraphrase.
- *"…at a matched false-positive operating point…"* Fixed-FPR reporting exists in isolation: TPR@1% FPR collapse under recursive paraphrase (A11), FPR disparity findings (A13), conformal FPR upper bounds (A14), fixed-FPR watermark claims (B1). None of these reports calibration or abstention alongside the FPR-matched numbers.
- *"…under paraphrase stress…"* Paraphrase-robustness studies (A5, A11, A12, A15) report accuracy/recall/FPR-style metrics under attack, never calibration or abstention behavior under attack.
- *"On an open corpus with an open abstaining decision head"* is a property of the proposed artifact (RAID/MAGE corpora are open, A7/A15; the head is to be built), constraining the claim to the reproducible setting rather than to closed products.

## Two known-false framings (explicitly rejected — do not use)

1. **"No one has ever built a System One style decision model for this task."** False in the broad sense: an entire open decision-model family exists and reports calibration numbers (JEV-9B ECE 0.0007/Brier 0.0015 on its card, E2; KEV adapters tagged `calibration`, E4; vendor claims of calibrated typed outputs, E1). What is true is narrower: none of them is evaluated as a detector with calibration + abstention metrics under paraphrase at matched FPR.
2. **"No one has ever reported calibration for detection."** False if "calibration" is stretched: watermark p-values (B1) and conformal FPR bounds (A14) are calibrated *statistical* statements about error rates, and JEV-card ECE/Brier (E2) is calibration of a decision head. What is true is narrower: no detection work reports ECE/Brier calibration of its own detection probabilities, let alone jointly with abstention at matched FPR under paraphrase.

## Unknowns remaining (unverified negatives are not findings)

1. Full-text content of any paper abstracted here only from abstract/API metadata — a paper could report ECE in a table its abstract never mentions. Highest-risk cases: Ghostbuster (scores exist, calibration unreported in abstract), Binoculars (low-FPR regime, appendix unexamined), the MCP conformal paper (appendix may contain ablations resembling selective prediction), the xsci within-document screening paper (C6, full text not examined, venue standing unverified).
2. RAID leaderboard metric columns (A15): the leaderboard is a JS app; if it ranks by TPR@fixed-FPR, that strengthens the "matched-FPR exists in isolation" clause but does not touch calibration/abstention. Not statically verifiable from this machine without a browser run.
3. Closed commercial detectors (e.g. GPTZero-class products): endpoint behavior changes over time and was deliberately excluded from the register; no claim is made about them.
4. Non-English and grey-literature (theses, tech reports, preprints after 2026-10-04): the OpenAlex/arXiv searches are keyword-bound; a differently-worded ("refusal", "triage", "deferral") detection-abstention paper could have been missed. "Deferral"/"triage" synonyms were not exhaustively searched.
5. The digest corrections in `prior-art.md` (DetectGPT id, HuGaDB id, JEV-9B date) assume the arXiv API as ground truth; if the digest lanes used a different identifier scheme, reconcile before citing.
