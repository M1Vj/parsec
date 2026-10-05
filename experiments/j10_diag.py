import os, glob, time
print("DIAG", time.time())
for p in sorted(glob.glob("/content/parsec_out/*")):
    try:
        print(p, os.path.getsize(p))
    except Exception as e:
        print(p, e)
print("done")
