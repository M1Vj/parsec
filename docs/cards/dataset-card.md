# Dataset Card — PARSEC evaluation slice (`parsec_slice`)

Status: draft packaging artefact (lane J08-packaging, 2026-10-04/05). Describes the
released slice artefacts in `results/`; the upstream corpus remains RAID.

## Dataset Details

- **Name:** PARSEC evaluation slice (`results/parsec_slice.parquet` +
  `results/parsec_slice_manifest.json`, sha256 `50f8b6df…eb666a7`).
- **Upstream corpus:** `liamdugan/raid` — "RAID: A Shared Benchmark for Robust
  Evaluation of Machine-Generated Text Detectors" (ACL 2024, arXiv 2405.07940).
  Code: https://github.com/liamdugan/raid. Corpus card: `docs/data-card.md`.
- **Pinned revision:** `865cac74188466cb0c3b7574a10204007b57a459`
  (lastModified 2024-09-17), licence **MIT**, gated false.
  Source: `configs/base_corpus.yaml:16-20`, `docs/data-card.md:9-20`.
- **Slice construction (measured):** streamed `raid/train`, leading-800 rows for
  each of 5 conditions (`none`, `synonym`, `paraphrase`, `homoglyph`, `number`) →
  4000 rows. Schema: the 11 labelled RAID columns (`id, adv_source_id, source_id,
  model, decoding, repetition_penalty, attack, domain, title, prompt, generation`).
  Source: `docs/RESULTS.md:27-29`.
- **Partition:** group-aware by `source_id` (one human source fans out to many
  attacked rows; splitting by row would leak), seed 1337: fit 2750 rows
  (345 groups), calib 660 (74), eval 590 (74). Manifests `results/manifest_p1.json`
  (`949923db…`) and `results/calibration_eval_manifest.json` (`21c6c50d…`), both
  `verify_manifest`-clean. Source: `docs/RESULTS.md:30-32`.
- **Size on disk:** ~3 MB slice transferred to Colab (model weights ~2.5 GB are not
  data). Source: `docs/RESULTS.md:18-20`.
- **License:** MIT (inherited from upstream; `configs/base_corpus.yaml:14`).
- **Languages:** slice covers English `abstracts` only (see Limitations);
  upstream card also declares `cs`/`de` extra domains, which are not in the slice.

## Intended Use

- **Intended:** evaluating calibrated, abstaining detection heads at matched
  false-positive operating points (primary 1%, secondary 5%) under paraphrase
  stress, with temperature fitted on calib and reported on eval exactly once per
  model. Protocol: `PREREGISTRATION.md` §2–§4; partitions: `configs/splits.yaml`.
- **Fitting / threshold discipline:** fit heads on fit; fit temperature and
  conformal/FPR thresholds on calib; report on eval. Fitting temperature on eval
  is forbidden (`PREREGISTRATION.md` §2.5). `raid_test` (2-column unlabeled
  holdout) is for blind checks only, not fitting or threshold selection
  (`configs/base_corpus.yaml:36-39`).
- **Out of scope:** training a production detector; any claim about closed
  generators, non-English text, or domains outside the slice.

## Structure

- `results/parsec_slice.parquet` — 4000 rows, 11 columns (order per
  `docs/data-card.md:24-28`).
- `results/partition.json` — split ids (fit/calib/eval).
- `results/parsec_slice_manifest.json`, `results/manifest_p1.json`,
  `results/calibration_eval_manifest.json` — provenance + hashes.
- `results/parsec_slice_split.parquet` — materialised split artefact (see manifest).
- Per-example scored outputs referencing this slice: `results/mbert_probs_seed*.json`,
  `results/kev_probs_*.json` (1250 calib+eval rows each), aggregated in
  `results/summary.json` + `results/by_cell.json`.

## Limitations

1. **Stream-order coverage.** The leading-row stream covers only domain `abstracts`
   and generators `human`/`llama-chat`; other RAID domains/generators are
   unrepresented. Affects generalisability, not validity. Source: `docs/RESULTS.md:33-36`.
2. **Small eval.** 590 rows (~118/attack); 1%-FPR points sit on ~74 negatives per
   attack; bootstrap CIs are wide; paraphrase-vs-clean risk-difference tests include
   0. Source: `docs/RESULTS.md:98-100`.
3. **No non-native control.** The `raid/extra` Czech/German control slice was not
   materialised. Source: `docs/RESULTS.md:105-106`.
4. **Dose middle order unverified.** Only the endpoints are fixed by construction
   (`none` control, `paraphrase` full-rewrite anchor); intra-tier ordering among
   the 10 middle conditions is unverified (`configs/attack_matrix.yaml:12-28`,
   `docs/data-card.md:45-54`). The slice uses `synonym` as the mid-dose lexical
   probe by designation, not by measured rank.
5. **Count discrepancy on record.** Paper describes 12 adversarial attacks; the
   served card enumerates 11 named values + observed `none` = 12 served conditions.
   Mapping ambiguity is unverified. Source: `docs/data-card.md:62-66`.

## Provenance

All slice facts were fetched 2026-10-04 via the lane wrapper that unsets the
machine's LLM-dispatcher proxy (plain fetch 403s on this host); nothing inferred
from the paper alone. Provenance per field: `docs/data-card.md`; API endpoints:
`configs/base_corpus.yaml:21-26`.

## Ethics

- Human-written control rows are published RAID rows under the MIT corpus license;
  no new personal data was collected.
- The unmeasured non-native slice (Limitation 3) is the principal fairness exposure:
  do not use this slice to assert detector fairness across writer populations.

<!-- PLACEHOLDER-SLICE-REFRESH
     If the results lane regenerates or extends the slice (more rows, more
     conditions, materialised non-native control), update "Dataset Details" row
     counts/hashes and strike the corresponding Limitation item, keeping the rest
     of the prose unchanged. This placeholder is not a result. -->
