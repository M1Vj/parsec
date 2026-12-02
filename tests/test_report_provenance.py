"""Report source provenance with real, isolated Git layouts."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from parsec import report


@unittest.skipUnless(shutil.which("git"), "Git executable is required")
class ReportProvenanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def git(self, directory, *args):
        return subprocess.check_output(
            [
                "git", "-C", str(directory),
                "-c", "user.name=Test Fixture",
                "-c", "user.email=fixture@example.invalid",
                "-c", "commit.gpgsign=false",
                *args,
            ],
            text=True,
        ).strip()

    def module_path(self, relative_path):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def repository(self, name):
        directory = self.root / name
        directory.mkdir()
        self.git(directory, "init", "-q")
        self.git(directory, "commit", "--allow-empty", "-qm", name)
        return directory

    def revision(self, module):
        with patch.object(report, "__file__", str(module)):
            return report._git_sha()

    def test_standalone_install_returns_unknown(self):
        module = self.module_path("site-packages/parsec/report.py")
        self.assertEqual(self.revision(module), "unknown")

    def test_unrelated_checkout_does_not_leak_revision_into_report(self):
        other = self.repository("other")
        module = self.module_path(
            "other/.venv/lib/python3/site-packages/parsec/report.py"
        )
        pred = self.root / "predictions"
        pred.mkdir()
        labels = np.tile([0, 1], 20)
        np.savez(
            pred / "rung0__frozen__none__seed7.npz",
            y_true=labels, y_prob=np.where(labels, 0.9, 0.1),
        )
        out = self.root / "out"
        with (
            patch.object(report, "__file__", str(module)),
            patch.object(report, "_has_matplotlib", return_value=False),
        ):
            report.render(pred, out, bootstrap_resamples=100)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["versions"]["git_sha"], "unknown")
        self.assertNotEqual(
            summary["versions"]["git_sha"], self.git(other, "rev-parse", "HEAD")
        )

    def test_source_layout_must_be_tracked_at_its_own_root(self):
        repo = self.repository("source")
        root_module = self.module_path("source/src/parsec/report.py")
        nested = self.module_path("source/copied/src/parsec/report.py")
        self.assertEqual(self.revision(root_module), "unknown")
        self.git(repo, "add", "src/parsec/report.py", "copied/src/parsec/report.py")
        self.git(repo, "commit", "-qm", "source files")
        expected = self.git(repo, "rev-parse", "HEAD")
        self.assertEqual(self.revision(root_module), expected)
        self.assertEqual(self.revision(nested), "unknown")

        linked = self.root / "linked"
        self.git(repo, "worktree", "add", "-q", "--detach", str(linked), expected)
        self.assertEqual(self.revision(linked / "src/parsec/report.py"), expected)

    def test_checkout_ignores_inherited_git_directory(self):
        source = self.repository("source")
        other = self.repository("other")
        module = self.module_path("source/src/parsec/report.py")
        self.module_path("other/src/parsec/report.py")

        for repo in (source, other):
            self.git(repo, "add", "src/parsec/report.py")
            self.git(repo, "commit", "-qm", f"track module in {repo.name}")

        expected = self.git(source, "rev-parse", "HEAD")
        other_head = self.git(other, "rev-parse", "HEAD")
        self.assertNotEqual(expected, other_head)
        with patch.dict("os.environ", {"GIT_DIR": str(other / ".git")}):
            self.assertEqual(self.revision(module), expected)

    @unittest.skipIf(os.name == "nt", "Windows does not support trailing-space paths")
    def test_checkout_path_may_end_in_a_space(self):
        self.assert_tracked_revision("source ")

    def test_sha256_checkout_reports_its_revision(self):
        self.assert_tracked_revision("sha256", object_format="sha256")

    def assert_tracked_revision(self, name, *, object_format=None):
        if object_format is None:
            repo = self.repository(name)
        else:
            repo = self.root / name
            repo.mkdir()
            result = subprocess.run(
                ["git", "-C", str(repo), "init", "-q",
                 f"--object-format={object_format}"],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                self.skipTest(f"Git does not support {object_format} repositories")
        module = self.module_path(Path(name) / "src/parsec/report.py")
        self.git(repo, "add", "src/parsec/report.py")
        self.git(repo, "commit", "-qm", "track module")
        expected = self.git(repo, "rev-parse", "HEAD")
        if object_format == "sha256":
            self.assertEqual(len(expected), 64)
        self.assertEqual(self.revision(module), expected)
