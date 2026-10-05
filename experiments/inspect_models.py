"""Inspect kev-0.8b + ModernBERT structures (read-only, CPU)."""
import json, urllib.request
for mid in ["jaredpalmer/kev-0.8b", "Qwen/Qwen3.5-0.8B-Base", "answerdotai/ModernBERT-base"]:
    r = urllib.request.urlopen(f"https://huggingface.co/api/models/{mid}")
    info = json.load(r)
    print("=" * 80)
    print(mid, "sha:", info.get("sha"))
    sibs = [s.get("rfilename") for s in info.get("siblings", [])]
    print(f"({len(sibs)} files)")
    for s in sibs[:40]:
        print("  ", s)
import transformers
print("transformers:", transformers.__version__)
