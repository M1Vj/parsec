"""J10T rung2: frozen ModernBERT-base encoder + LR probe, 3 seeds, from uploaded slice."""
import sys
sys.argv = ["j10b_driver.py",
            "--from-slice", "/content/slice/parsec_slice.parquet",
            "--target-sources", "8000",
            "--train-seeds", "42,1337,2026",
            "--run-rung1", "0", "--run-rung2", "1", "--run-rung0", "0",
            "--out", "/content/parsec_out"]
exec(open("/content/slice/j10b_driver.py").read())
