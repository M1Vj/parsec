"""Show top of api.py."""
import subprocess
print(subprocess.run(["sed", "-n", "1,43p", "/content/kev/kev/api.py"], capture_output=True, text=True).stdout[:4000])
