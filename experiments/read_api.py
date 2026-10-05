"""Show SystemOneRequest schema + example from spike ticket."""
import subprocess
out = subprocess.run(["grep", "-n", "class SystemOneRequest", "-A", "40", "/content/kev/kev/api.py"], capture_output=True, text=True).stdout
print(out[:6000])
