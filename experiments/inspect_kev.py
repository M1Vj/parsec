"""Read kev-0.8b small config files to learn the head API."""
import json, urllib.request
base = "https://huggingface.co/jaredpalmer/kev-0.8b/resolve/main"
for f in ["adapter_config.json", "training_config.json", "provenance.json", "result.json", "training_metrics.json", "README.md"]:
    try:
        txt = urllib.request.urlopen(f"{base}/{f}").read().decode("utf-8", "replace")
        print("=" * 80)
        print(f, f"({len(txt)} bytes)")
        print(txt[:3000])
    except Exception as e:
        print(f, "FAILED", repr(e)[:200])
