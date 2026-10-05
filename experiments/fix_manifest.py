"""P1b: regenerate manifest from existing parquet (runs on Colab)."""
import json, hashlib
import pandas as pd
df = pd.read_parquet("/content/parsec_slice.parquet")
print("rows:", len(df), "cols:", list(df.columns))
print(df['attack'].value_counts().to_dict())
gb = df.groupby(['attack','model']).size()
by_am = {f"{a}||{m}": int(v) for (a, m), v in gb.items()}
manifest = {
    "dataset": "liamdugan/raid",
    "revision": "865cac74188466cb0c3b7574a10204007b57a459",
    "config": "raid",
    "attacks": ["none","synonym","paraphrase","homoglyph","number"],
    "per_cell_target": 800,
    "counts": {k: int(v) for k, v in df['attack'].value_counts().items()},
    "total": int(len(df)),
    "slice_sha256": hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest(),
    "label_rule": "y=1 iff model != 'human'",
    "human_rows": int((df['model'] == 'human').sum()),
    "machine_rows": int((df['model'] != 'human').sum()),
    "by_attack_model": by_am,
    "domains": sorted(df['domain'].dropna().unique().tolist()),
}
open("/content/parsec_slice_manifest.json","w").write(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2)[:2500])
import os
print(os.path.getsize("/content/parsec_slice.parquet"), "bytes parquet")
