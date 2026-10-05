"""Launch kev.serve detached on port 8009 (spike recipe)."""
import subprocess, os, time, urllib.request, json
print(subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,nounits"],
                      capture_output=True, text=True).stdout)
# torchao isolation fix from spike (shared env untouched)
r = subprocess.run(["pip", "install", "--target=/content/pylibs", "--upgrade", "torchao"],
                   capture_output=True, text=True)
print("torchao:", r.stdout[-500:] if r.stdout else "", r.stderr[-500:] if r.stderr else "")
env = dict(os.environ, PYTHONPATH="/content/kev:/content/pylibs")
log = open("/content/kevserve.log", "ab", buffering=0)
p = subprocess.Popen(["nohup", "python", "-m", "kev.serve", "--run", "jaredpalmer/kev-0.8b",
                      "--port", "8009"], cwd="/content/kev", env=env,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print("server pid:", p.pid)
for i in range(40):
    time.sleep(15)
    try:
        m = json.load(urllib.request.urlopen("http://127.0.0.1:8009/v1/models", timeout=10))
        print("MODELS:", json.dumps(m)[:400])
        break
    except Exception as e:
        print(f"poll {i}: {repr(e)[:120]}", flush=True)
else:
    print("SERVER NOT READY")
print(subprocess.run(["tail", "-n", "15", "/content/kevserve.log"], capture_output=True, text=True).stdout[-3000:])
