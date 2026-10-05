"""Clone kev repo and show serve API (CPU, no model load)."""
import subprocess, os, glob
os.chdir("/content")
if not os.path.exists("/content/kev"):
    print(subprocess.run(["git", "clone", "--depth", "1", "https://github.com/jaredpalmer/kev"], capture_output=True, text=True))
else:
    print("kev dir exists")
print(subprocess.run(["ls", "-la", "/content/kev"], capture_output=True, text=True).stdout[:2000])
print(subprocess.run(["ls", "/content/kev/src/kev" if os.path.exists("/content/kev/src/kev") else "/content/kev"], capture_output=True, text=True).stdout[:2000])
