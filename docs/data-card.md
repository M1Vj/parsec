# PARSEC data card — corpus of record (observed, 2026-10-04)

Status: OBSERVED. Everything below was fetched on 2026-10-04 via the lane
wrapper `/var/folders/46/0ws3y4716x75ky8sfg0p3jb00000gn/T/opencode/jevlab/nx`
(which unsets the broken LLM-dispatcher proxy). Nothing below is inferred.

## Corpus identity

- Hugging Face dataset **`liamdugan/raid`** — "RAID: A Shared Benchmark for Robust
  Evaluation of Machine-Generated Text Detectors" (ACL 2024, arXiv 2405.07940).
- HF API (`huggingface.co/api/datasets/liamdugan/raid`, HTTP 200):
  revision `865cac74188466cb0c3b7574a10204007b57a459`,
  lastModified `2024-09-17`, gated `false`, license **`mit`**,
  languages `en/cs/de`, downloads `4986`, likes `28`, usedStorage `21604584574`
  (~21.6 GB — full corpus never fits the lane's 50 MB budget; stream only).
- Paper: Dugan et al., "RAID: A Shared Benchmark for Robust Evaluation of
  Machine-Generated Text Detectors", ACL 2024, https://arxiv.org/abs/2405.07940.
  EVIDENCE-INDEX records L04 lanes verifying the paper page and PDF.
- Code: https://github.com/liamdugan/raid (217 stars, last pushed 2026-10-02,
  per EVIDENCE-INDEX L04).

## Observed schema (datasets-server `first-rows`, HTTP 200)

Labeled configs expose **11 columns**, in order:
`id, adv_source_id, source_id, model, decoding, repetition_penalty, attack,
domain, title, prompt, generation`.
All are strings; `decoding`/`repetition_penalty`/`prompt` are null on
human-written rows.

- Config **`raid`**: splits `train` (2.27M rows parquet / 5.38M est) and
  `extra` (2.04M rows parquet; no estimated-rows figure served).
- Config **`raid_test`**: split `test` (672K rows) with **2 columns only
  (`id`, `generation`)** — unlabeled holdout, excluded from every matrix.
- Card-declared facets: 11 generator models
  (`chatgpt gpt4 gpt3 gpt2 llama-chat mistral mistral-chat mpt mpt-chat cohere
  cohere-chat`, plus observed `human` rows with `attack='none'`);
  12 attack conditions (11 named + `none`);
  8 train domains (`abstracts books news poetry recipes reddit reviews wiki`)
  plus extra-only `code`, `czech`, `german` — the last two are the
  non-native-English control slice.
- Observed row 0 (`raid/train`): a human `abstracts` row with
  `attack='none'`, null `prompt` — the no-attack endpoint of the dose scale
  is real data, not an assumption.

## Paraphrase-dose ordering — what is published vs unverified

- Published endpoint: the corpus-native **`paraphrase`** attack (the RAID
  paper's paraphrase condition; exact paraphraser checkpoint NOT verified by
  this lane) is the only full-text semantic rewrite among the conditions. It is the dose-scale anchor **by construction**; that its
  empirical degradation rank is maximal is UNVERIFIED and awaits P2.
- Verified zero: `attack='none'` rows exist in the labeled configs.
- Everything between (`dose_tier: 1`, ten conditions) has **no verified order** —
  `attack_matrix.yaml` assigns no intra-tier ranking. Any other lane that needs
  a total order must measure it; do not read one out of this card.

## Not verified by this lane

Row counts above are datasets-server estimates (parquet vs estimated differ);
per-stratum human/model balance is unmeasured (P1 measures it on streamed
batches); the dose middle order is unverified (see above); no Colab run, no
training, no model download, no corpus download (>50 MB) was performed.
Count discrepancy on record: the RAID paper/EVIDENCE-INDEX describe 12
adversarial attacks, but the dataset card enumerates 11 named attack values
(`none` observed as the 12th condition in served rows). Whether one paper
attack maps to two card values or one is unshipped is unverified — the matrix
uses exactly the 11 card-named + `none` = 12 served conditions, nothing more.
