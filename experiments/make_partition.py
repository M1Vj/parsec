"""Partition the P1 slice group-aware by source_id (seed 1337) + emit manifests."""
import hashlib
import json
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from parsec.manifest import emit_manifest, verify_manifest, write_manifest

SEED = 1337
df = pd.read_parquet("results/parsec_slice.parquet")
groups = np.array(sorted(df["source_id"].unique().tolist()))
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(groups))
n = len(groups)
n_fit = int(round(0.70 * n))
n_cal = int(round(0.15 * n))
fit_ids = set(groups[perm[:n_fit]].tolist())
cal_ids = set(groups[perm[n_fit:n_fit + n_cal]].tolist())
eval_ids = set(groups[perm[n_fit + n_cal:]].tolist())
df["split"] = df["source_id"].map(
    lambda s: "fit" if s in fit_ids else ("calib" if s in cal_ids else "eval"))
df.to_parquet("results/parsec_slice_split.parquet", index=False)
print(df["split"].value_counts().to_dict(), "groups:", len(fit_ids), len(cal_ids), len(eval_ids))

part = {"seed": SEED, "group_key": "source_id",
        "fit_source_ids": sorted(fit_ids), "calib_source_ids": sorted(cal_ids),
        "eval_source_ids": sorted(eval_ids),
        "counts": df["split"].value_counts().to_dict()}
json.dump(part, open("results/partition.json", "w"), indent=2)

slice_m = json.load(open("results/parsec_slice_manifest.json"))
cells = [{"source_config": "raid", "source_split": "train", "attack": a,
          "generator_models": ["human", "llama-chat"],
          "class_balance": {"human": 493, "llama-chat": 307}}
         for a in ["none", "synonym", "paraphrase", "homoglyph", "number"]]
corpus = {"dataset": "liamdugan/raid",
          "revision": "865cac74188466cb0c3b7574a10204007b57a459",
          "slice_sha256": slice_m["slice_sha256"]}
m1 = emit_manifest(cells, corpus=corpus,
                  splits_ref={"seed": SEED, "group_key": "source_id",
                              "fractions": {"fit": 0.70, "calib": 0.15, "eval": 0.15}})
write_manifest(m1, "results/manifest_p1.json")
m2 = emit_manifest(cells, corpus=corpus,
                   splits_ref={"seed": SEED, "group_key": "source_id",
                               "partitions": {k: len(v) for k, v in
                                 [("fit", part["fit_source_ids"]),
                                  ("calib", part["calib_source_ids"]),
                                  ("eval", part["eval_source_ids"])]},
                               "purpose": "temperature-scaling + conformal calib; eval reporting"})
write_manifest(m2, "results/calibration_eval_manifest.json")
assert verify_manifest("results/manifest_p1.json") and verify_manifest("results/calibration_eval_manifest.json")
print("manifests ok", m1["manifest_sha256"][:16], m2["manifest_sha256"][:16])
