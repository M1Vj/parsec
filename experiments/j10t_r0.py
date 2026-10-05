"""J10T rung0: kev-0.8b zero-shot PILOT (eval~100/attack, calib~50/attack),
3 wording-seeds, from uploaded slice."""
import sys
sys.argv = ["j10b_driver.py",
            "--from-slice", "/content/slice/parsec_slice.parquet",
            "--target-sources", "8000",
            "--train-seeds", "42,1337,2026",
            "--run-rung1", "0", "--run-rung2", "0", "--run-rung0", "1",
            "--kev-eval-per", "100", "--kev-calib-per", "50",
            "--out", "/content/parsec_out"]
exec(open("/content/slice/j10b_driver.py").read())
