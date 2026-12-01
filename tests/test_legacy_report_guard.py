from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LegacyReportGuardTest(unittest.TestCase):
    def test_legacy_replay_stops_without_overwriting_results(self):
        script = Path(__file__).resolve().parents[1] / "experiments" / "compute_metrics.py"
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            original = b"historical artifact\n"
            archives = [results / "summary.json", results / "by_cell.json"]
            for archive in archives:
                archive.write_bytes(original)
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", str(script)],
                cwd=tmp,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, b"")
            self.assertIn(b"Legacy PARSEC replay is disabled", result.stderr)
            self.assertIn(b"/parsec/issues/28", result.stderr)
            self.assertEqual(set(results.iterdir()), set(archives))
            for archive in archives:
                self.assertEqual(archive.read_bytes(), original)
