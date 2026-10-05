"""Verify HF ids resolve before use (acceptance gate)."""
import json, urllib.request
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "parsec-verify/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())
# dataset revision
d = get("https://huggingface.co/api/datasets/liamdugan/raid")
print("dataset id:", d.get("id"))
print("sha:", d.get("sha"))
print("lastModified:", d.get("lastModified"))
print("license:", (d.get("cardData") or {}).get("license"))
# models
for m in ["answerdotai/ModernBERT-base", "jaredpalmer/kev-0.8b", "Qwen/Qwen3.5-0.8B-Base"]:
    try:
        mm = get(f"https://huggingface.co/api/models/{m}")
        print(m, "OK sha=", mm.get("sha"), "tags=", str((mm.get("tags") or [])[:6]))
    except Exception as e:
        print(m, "FAIL", e)
# datasets-server first-rows probe
import urllib.parse
for cfg, split in [("raid","train"),("raid","extra")]:
    url = ("https://datasets-server.huggingface.co/first-rows?dataset=%s&config=%s&split=%s"
           % (urllib.parse.quote("liamdugan/raid",safe=""), cfg, split))
    req = urllib.request.Request(url, headers={"User-Agent":"parsec-verify/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read(2000000)
    payload = json.loads(raw.decode())
    feats = payload.get("features") or payload.get("columns") or list((payload.get("rows") or [{}])[0].keys() if payload.get("rows") else [])
    print(cfg, split, "num_rows_total(server):", payload.get("num_rows_total"), "features:", [f.get("name") if isinstance(f,dict) else f for f in (feats or [])][:14])
