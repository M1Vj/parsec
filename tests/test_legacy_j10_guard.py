"""Guarding the archived J10 wrapper must happen before any I/O."""
import ast
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LegacyJ10GuardTest(unittest.TestCase):
    def test_default_and_explicit_invocations_refuse_before_writing(self):
        repo = Path(__file__).resolve().parents[1]
        script = repo / "experiments" / "j10_render.py"
        # Never start the historical script if its unconditional guard is removed.
        module = ast.parse(script.read_text(encoding="utf-8"))
        self.assertIsNotNone(ast.get_docstring(module))
        first = module.body[1]
        self.assertIsInstance(first, ast.Raise)
        exit_call = first.exc
        self.assertIsInstance(exit_call, ast.Call)
        self.assertIsInstance(exit_call.func, ast.Name)
        self.assertEqual(exit_call.func.id, "SystemExit")
        self.assertEqual(len(exit_call.args), 1)
        self.assertIsInstance(exit_call.args[0], ast.Constant)
        self.assertFalse(exit_call.keywords)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            results = root / "results"
            results.mkdir()
            sentinel = results / "summary.json"
            sentinel.write_bytes(b"synthetic archive sentinel\n")
            for args in ([], ["--predictions", "unopened-fixture", "--out", "fresh-output"]):
                with self.subTest(args=args):
                    proc = subprocess.run(
                        [sys.executable, "-I", str(script), *args],
                        cwd=root, capture_output=True, text=True, timeout=15,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("Historical J10 renderer disabled", proc.stderr)
                    self.assertIn("parsec-report", proc.stderr)
                    self.assertEqual(sentinel.read_bytes(), b"synthetic archive sentinel\n")
                    self.assertFalse((root / "fresh-output").exists())
