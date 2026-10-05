"""J10T check: validate upload+exec plumbing (no GPU work).
Loads the uploaded slice, repartitions, writes manifest only.
"""
import sys
sys.argv = ["j10b_driver.py",
            "--from-slice", "/content/slice/parsec_slice.parquet",
            "--target-sources", "8000",
            "--train-seeds", "42",
            "--run-rung1", "0", "--run-rung2", "0", "--run-rung0", "0",
            "--out", "/content/parsec_out"]
exec(open("/content/slice/j10b_driver.py").read())
