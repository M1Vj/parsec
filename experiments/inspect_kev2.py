"""Read kev README usage section + adapter config."""
import urllib.request
base = "https://huggingface.co/jaredpalmer/kev-0.8b/resolve/main"
txt = urllib.request.urlopen(f"{base}/README.md").read().decode("utf-8", "replace")
i = txt.find("## Usage")
print(txt[i:i + 6000])
print("====adapter_config====")
print(urllib.request.urlopen(f"{base}/adapter_config.json").read().decode()[:2000])
