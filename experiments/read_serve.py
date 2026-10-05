"""Show kev serve module surface."""
import subprocess
print(subprocess.run(["ls", "/content/kev/kev"], capture_output=True, text=True).stdout[:3000])
print(subprocess.run(["wc", "-l", "/content/kev/kev/serve.py"], capture_output=True, text=True).stdout)
print(subprocess.run(["sed", "-n", "1,150p", "/content/kev/kev/serve.py"], capture_output=True, text=True).stdout[:8000])
