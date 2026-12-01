"""Synthetic acceptance for the opt-in fresh-output CLI mode."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class FreshOutputTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.predictions = self.root / "predictions"
        self.predictions.mkdir()
        self.source = self.predictions / "rung0__frozen__none__seed7.npz"
        np.savez(self.source, y_true=np.array([0, 1] * 20),
                 y_prob=np.array([0.1, 0.9, 0.3, 0.65] * 10))
        self.before = self.source.read_bytes()

    def command(self, *args, valid_input=True):
        source = self.predictions if valid_input else self.root / "absent"
        return [sys.executable, "-m", "parsec.cli", "--predictions", str(source), *args]

    def run_cli(self, *args, valid_input=True):
        return subprocess.run(self.command(*args, valid_input=valid_input),
                              cwd=self.root, capture_output=True, text=True, timeout=40)

    def assertRefused(self, proc, message):
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn(message, proc.stderr)
        self.assertEqual(self.source.read_bytes(), self.before)

    def test_fresh_mode_matches_all_default_output_bytes(self):
        normal = self.root / "normal"
        fresh = self.root / "fresh"
        for output, flags in ((normal, ()), (fresh, ("--fresh-output",))):
            proc = self.run_cli("--out", str(output), "--results-md", str(output / "RESULTS.md"),
                                "--bootstrap-resamples", "100", "--quiet", *flags)
            self.assertEqual(proc.returncode, 0, proc.stderr)
        files = {p.relative_to(normal) for p in normal.rglob("*") if p.is_file()}
        self.assertEqual(len(files), 5)
        self.assertEqual(files, {p.relative_to(fresh) for p in fresh.rglob("*") if p.is_file()})
        for rel in files:
            self.assertEqual((fresh / rel).read_bytes(), (normal / rel).read_bytes(), rel)
        self.assertEqual(self.source.read_bytes(), self.before)

    def test_fresh_accepts_equivalent_relative_and_absolute_components(self):
        output = self.root / "fresh"
        markdown = output / "RESULTS.md"
        proc = self.run_cli("--out", "." + os.sep + "fresh", "--fresh-output",
                            "--results-md", str(markdown), "--bootstrap-resamples", "100")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(markdown.is_file())
        self.assertEqual(self.source.read_bytes(), self.before)

    def test_fresh_refuses_an_existing_directory_even_if_empty(self):
        output = self.root / "existing"
        output.mkdir()
        proc = self.run_cli("--out", str(output), "--fresh-output")
        self.assertRefused(proc, "fresh report output already exists")
        self.assertEqual(list(output.iterdir()), [])
        (output / "summary.json").write_text("synthetic sentinel", encoding="utf-8")
        proc = self.run_cli("--out", str(output), "--fresh-output")
        self.assertRefused(proc, "fresh report output already exists")
        self.assertEqual((output / "summary.json").read_text(encoding="utf-8"), "synthetic sentinel")
        self.assertEqual({p.name for p in output.iterdir()}, {"summary.json"})

    def test_fresh_refuses_an_existing_file_or_dangling_link(self):
        existing = self.root / "existing-file"
        existing.write_bytes(b"synthetic sentinel")
        proc = self.run_cli("--out", str(existing), "--fresh-output")
        self.assertRefused(proc, "fresh report output already exists")
        self.assertEqual(existing.read_bytes(), b"synthetic sentinel")
        link = self.root / "broken"
        target = self.root / "uncreated-target"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        proc = self.run_cli("--out", str(link), "--fresh-output")
        self.assertRefused(proc, "fresh report output already exists")
        self.assertTrue(link.is_symlink())
        self.assertFalse(target.exists())

    def test_fresh_requires_existing_parent_and_contained_markdown(self):
        missing = self.root / "missing"
        proc = self.run_cli("--out", str(missing / "report"), "--fresh-output")
        self.assertRefused(proc, "needs an existing parent directory")
        self.assertFalse(missing.exists())
        outside = self.root / "outside.md"
        outside.write_bytes(b"synthetic note")
        output = self.root / "new-output"
        proc = self.run_cli("--out", str(output), "--fresh-output", "--results-md", str(outside))
        self.assertRefused(proc, "Markdown output must be directly inside")
        self.assertFalse(output.exists())
        self.assertEqual(outside.read_bytes(), b"synthetic note")

    def test_looping_markdown_parent_is_a_clean_refusal(self):
        loop = self.root / "loop"
        try:
            loop.symlink_to(loop.name, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        output = self.root / "new-output"
        proc = self.run_cli("--out", str(output), "--fresh-output",
                            "--results-md", str(loop / "RESULTS.md"))
        # Python 3.13+ may leave a symlink loop unresolved instead of raising.
        self.assertRefused(proc, "fresh report Markdown output")
        self.assertNotIn("Traceback", proc.stderr)
        self.assertFalse(output.exists())
        self.assertTrue(loop.is_symlink())

    def test_fresh_does_not_silently_retarget_unreachable_markdown(self):
        output = self.root / "new-output"
        requested = output / "missing" / ".." / "RESULTS.md"
        proc = self.run_cli("--out", str(output), "--fresh-output",
                            "--results-md", str(requested))
        self.assertRefused(proc, "Markdown output must be directly inside")
        self.assertFalse(output.exists())

    def test_fresh_rejects_an_alternate_case_parent(self):
        output = self.root / "new-output"
        alternate = self.root / "NEW-OUTPUT"
        existing = alternate / "RESULTS.md"
        alternate.mkdir()
        existing.write_bytes(b"synthetic note")
        # On an insensitive volume above already created --out itself.
        message = ("fresh report output already exists" if output.exists()
                   else "Markdown output must be directly inside")
        proc = self.run_cli("--out", str(output), "--fresh-output",
                            "--results-md", str(existing))
        self.assertRefused(proc, message)
        self.assertEqual(existing.read_bytes(), b"synthetic note")
        self.assertEqual({p.name for p in alternate.iterdir()}, {"RESULTS.md"})

    def test_fresh_markdown_does_not_strip_a_directory_designator(self):
        output = self.root / "new-output"
        for suffix in (os.sep, os.sep + "."):
            with self.subTest(suffix=suffix):
                requested = str(output / "RESULTS.md") + suffix
                proc = self.run_cli("--out", str(output), "--fresh-output",
                                    "--results-md", requested)
                self.assertRefused(proc, "Markdown output must be a file path")
                self.assertFalse(output.exists())

    def test_fresh_is_render_only_and_does_not_claim_for_invalid_input(self):
        proc = self.run_cli("--validate-only", "--fresh-output")
        self.assertRefused(proc, "--fresh-output requires --out")
        output = self.root / "not-created"
        proc = self.run_cli("--out", str(output), "--fresh-output", valid_input=False)
        self.assertRefused(proc, "predictions dir not found")
        self.assertFalse(output.exists())

    @staticmethod
    def stop_process(proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    def test_only_one_process_can_claim_the_same_new_directory(self):
        output = self.root / "claim"
        command = self.command("--out", str(output), "--fresh-output", "--quiet",
                               "--bootstrap-resamples", "100")
        first = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop_process, first)
        second = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop_process, second)
        captures = [p.communicate(timeout=40) for p in (first, second)]
        self.assertEqual(sorted([first.returncode, second.returncode]), [0, 2], captures)
        self.assertTrue(any("fresh report output already exists" in error for _, error in captures))
        self.assertTrue((output / "summary.json").is_file())
        self.assertEqual(self.source.read_bytes(), self.before)
