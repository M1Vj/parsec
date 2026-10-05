"""P1: stream RAID pinned revision, materialise slice (runs on Colab).
Attacks: none, synonym, paraphrase + homoglyph, number (5 cells x 800 rows).
Group-aware: keeps source_id; partition happens in P3 by source_id seed 1337.
Writes /content/parsec_slice.{parquet,json} + manifest json.
"""
import json, hashlib, collections
REV = "865cac74188466cb0c3b7574a10204007b57a459"
ATTACKS = ["none", "synonym", "paraphrase", "homoglyph", "number"]
PER_CELL = 800

from datasets import load_dataset
ds = load_dataset("liamdugan/raid", "raid", split="train", revision=REV, streaming=True)

counts = collections.Counter()
kept = []
seen_ids = set()
for row in ds:
    atk = row.get("attack")
    if atk not in ATTACKS:
        continue
    if counts[atk] >= PER_CELL:
        if all(counts[a] >= PER_CELL for a in ATTACKS):
            break
        continue
    rid = row.get("id")
    if rid in seen_ids:
        continue
    seen_ids.add(rid)
    kept.append({
        "id": rid,
        "adv_source_id": row.get("adv_source_id"),
        "source_id": row.get("source_id"),
        "model": row.get("model"),
        "decoding": row.get("decoding"),
        "repetition_penalty": row.get("repetition_penalty"),
        "attack": atk,
        "domain": row.get("domain"),
        "title": row.get("title"),
        "prompt": row.get("prompt"),
        "generation": row.get("generation"),
    })
    counts[atk] += 1

print("counts:", dict(counts), "total:", len(kept))
# if any cell short, top up from extra split
short = [a for a in ATTACKS if counts[a] < PER_CELL]
if short:
    print("topping up from extra:", short)
    ds2 = load_dataset("liamdugan/raid", "raid", split="extra", revision=REV, streaming=True)
    for row in ds2:
        atk = row.get("attack")
        if atk not in short:
            continue
        if counts[atk] >= PER_CELL:
            short = [a for a in ATTACKS if counts[a] < PER_CELL]
            if not short:
                break
            continue
        rid = row.get("id")
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        kept.append({
            "id": rid, "adv_source_id": row.get("adv_source_id"), "source_id": row.get("source_id"),
            "model": row.get("model"), "decoding": row.get("decoding"),
            "repetition_penalty": row.get("repetition_penalty"), "attack": atk,
            "domain": row.get("domain"), "title": row.get("title"), "prompt": row.get("prompt"),
            "generation": row.get("generation"),
        })
        counts[atk] += 1
    print("after topup:", dict(counts))

import pandas as pd
df = pd.DataFrame(kept)
df.to_parquet("/content/parsec_slice.parquet", index=False)
# content hash per row + manifest sidecar
def h(r):
    return hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()[:16]
manifest = {
    "dataset": "liamdugan/raid", "revision": REV, "config": "raid",
    "attacks": ATTACKS, "per_cell_target": PER_CELL,
    "counts": dict(counts), "total": len(kept),
    "slice_sha256": hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest(),
    "label_rule": "y=1 iff model != 'human'",
    "human_rows": int((df['model'] == 'human').sum()),
    "machine_rows": int((df['model'] != 'human').sum()),
    "by_attack_model": df.groupby(['attack','model']).size().to_dict(),
}
open("/content/parsec_slice_manifest.json","w").write(json.dumps(manifest, indent=2, default=str))
print(json.dumps(manifest, indent=2, default=str)[:2000])
