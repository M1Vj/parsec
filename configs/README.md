# configs/ — the PARSEC experiment matrix on paper
#
# Three files, one direction of dependence:
#
#   base_corpus.yaml  -- WHAT the corpus is (observed HF schema, pinned revision)
#   attack_matrix.yaml -- WHICH stress axis (paraphrase-dose tiers, reuse-only)
#   splits.yaml        -- HOW it is partitioned (source_id-grouped, seeded)
#
# Rules:
# - `base_corpus.yaml` records OBSERVED values only (see docs/data-card.md for
#   route + timestamp of each observation). `unverified:` marks expectations.
# - `attack_matrix.yaml` reuses published corpus-native splits only. Tier-1
#   intra-order is UNVERIFIED by declaration; do not sort by it.
# - `splits.yaml` seeds are protocol. Bumping them bumps `version:`.
# - Full-corpus class balances are UNMEASURED until P1 streams the corpus.
#   Manifest rows carry `balance_source: measured|declared-unmeasured`.
#
# Smoke test (no download, no network):
#   python3 -m parsec.data --smoke
# which builds a synthetic miniature matrix, emits a manifest, and verifies it.
#
# Cache (streaming corpus reads only; smoke uses none):
#   $PARSEC_CACHE or ~/.cache/parsec  (see src/parsec/data.py `cache_dir()`)
#
# Runtime dependency: pyyaml (code also accepts a minimal built-in fallback for
# these three files, but pyyaml is the supported path).
