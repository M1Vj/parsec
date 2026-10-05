"""Show Question schema."""
import subprocess
out = subprocess.run(["grep", "-n", "class Question", "-A", "30", "/content/kev/kev/api.py"], capture_output=True, text=True).stdout
print(out[:4000])
out2 = subprocess.run(["grep", "-n", "def to_record", "-A", "30", "/content/kev/kev/api.py"], capture_output=True, text=True).stdout
print(out2[:3000])
