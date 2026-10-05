"""J10T rung1 seed2026: ModernBERT-base finetune, none-only, from uploaded slice."""
import sys
sys.argv = ["j10b_driver.py",
            "--from-slice", "/content/slice/parsec_slice.parquet",
            "--target-sources", "8000",
            "--train-seeds", "2026",
            "--run-rung1", "1", "--run-rung2", "0", "--run-rung0", "0",
            "--out", "/content/parsec_out"]
exec(open("/content/slice/j10b_driver.py").read())
