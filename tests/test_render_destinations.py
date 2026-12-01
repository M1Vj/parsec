"""Report paths must not accidentally alias one another or an input."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from parsec.report import ReportError, render


class RenderDestinationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.predictions = self.root / "predictions"
        self.predictions.mkdir()
        self.source = self.predictions / "rung0__frozen__none__seed7.npz"
        np.savez(self.source, y_true=np.array([0, 1] * 20),
                 y_prob=np.array([0.1, 0.9, 0.3, 0.65] * 10))
        self.before = self.source.read_bytes()
        self.out = self.root / "out"

    def assertRefused(self, target, expected):
        with self.assertRaisesRegex(ReportError, expected):
            render(self.predictions, self.out, results_md=target, bootstrap_resamples=100)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.source.read_bytes(), self.before)

    def test_output_alias_and_directory_collision(self):
        for target in (self.out / "summary.json", self.out / "SUMMARY.JSON",
                       self.out / "figures"):
            with self.subTest(target=target.name):
                self.assertRefused(target, "report output paths overlap")

    def test_normalized_path_cannot_traverse_a_planned_artifact(self):
        alternate = self.out / "table1.md" / ".." / "RESULTS.md"
        self.assertRefused(alternate, "report output paths overlap")

    def test_output_path_cannot_use_itself_as_a_parent(self):
        alternate = self.out / "RESULTS.md" / ".." / "RESULTS.md"
        self.assertRefused(alternate, "report output paths overlap")

    def test_unicode_equivalent_output_directory_is_refused(self):
        self.out = self.root / "r\u00e9sults"
        alternate = self.root / "re\u0301sults" / "summary.json"
        self.assertRefused(alternate, "report output paths overlap")
        self.assertFalse(alternate.parent.exists())

    def test_prediction_path_is_not_a_markdown_output(self):
        self.assertRefused(self.source, "report output overlaps a prediction input")

    def test_existing_prediction_link_is_not_a_markdown_output(self):
        linked = self.root / "linked.md"
        try:
            os.link(self.source, linked)
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        self.assertRefused(linked, "report output overlaps a prediction input")
        self.assertEqual(linked.read_bytes(), self.before)

    def test_missing_component_cannot_hide_existing_hard_link(self):
        alias = self.root / "alias.md"
        try:
            os.link(self.source, alias)
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        missing = self.root / "missing"
        self.assertRefused(missing / ".." / alias.name,
                           "report output overlaps a prediction input")
        self.assertFalse(missing.exists())
        self.assertEqual(alias.read_bytes(), self.before)

    def test_dangling_output_symlink_is_refused_before_writes(self):
        link = self.root / "dangling.md"
        try:
            link.symlink_to(self.out / "table1.md" / ".." / "RESULTS.md")
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        self.assertRefused(link, "report output must not be a dangling symlink")
        self.assertTrue(link.is_symlink())

    def test_missing_parent_cannot_make_a_dangling_link_reachable(self):
        link = self.root / "alias.md"
        target = self.root / "fresh.md"
        try:
            link.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        missing = self.root / "missing"
        self.assertRefused(missing / ".." / link.name,
                           "report output traverses a missing or non-directory parent")
        self.assertFalse(missing.exists())
        self.assertFalse(target.exists())
        self.assertTrue(link.is_symlink())

    def test_dangling_parent_link_is_not_a_creatable_directory(self):
        link = self.root / "broken-parent"
        target = self.root / "uncreated-directory"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        self.assertRefused(link / "RESULTS.md", "report output has a dangling directory link")
        self.assertTrue(link.is_symlink())
        self.assertFalse(target.exists())

    def test_symlink_redirect_to_a_prediction_is_refused(self):
        linked = self.root / "linked.md"
        try:
            linked.symlink_to(self.source)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        self.assertRefused(linked, "report output overlaps a prediction input")
        self.assertTrue(linked.is_symlink())

    def test_existing_standard_outputs_must_not_share_a_file(self):
        self.out.mkdir()
        table = self.out / "table1.md"
        summary = self.out / "summary.json"
        table.write_text("synthetic output sentinel", encoding="utf-8")
        try:
            os.link(table, summary)
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        with self.assertRaisesRegex(ReportError, "report output paths overlap"):
            render(self.predictions, self.out, bootstrap_resamples=100)
        self.assertEqual(table.read_text(encoding="utf-8"), "synthetic output sentinel")
        self.assertEqual(summary.read_bytes(), table.read_bytes())
        self.assertFalse((self.out / "figures").exists())

    def test_existing_directory_is_refused_before_any_artifact_writes(self):
        figures = self.out / "figures"
        figures.mkdir(parents=True)
        outside = self.root / "other"
        outside.mkdir()
        for name in ("calibration_reliability.png", "selective_risk_curve.png"):
            sentinel = outside / name
            sentinel.write_bytes(b"synthetic figure sentinel")
            try:
                (figures / name).symlink_to(sentinel)
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
        with self.assertRaisesRegex(ReportError, "report output must not be a directory"):
            render(self.predictions, self.out, results_md=figures, bootstrap_resamples=100)
        self.assertFalse((self.out / "table1.md").exists())
        self.assertFalse((self.out / "summary.json").exists())
        for sentinel in outside.iterdir():
            self.assertEqual(sentinel.read_bytes(), b"synthetic figure sentinel")

    def test_separate_output_can_be_intentionally_rendered_again(self):
        markdown = self.out / "RESULTS.md"
        render(self.predictions, self.out, results_md=markdown, bootstrap_resamples=100)
        summary = self.out / "summary.json"
        before = summary.read_bytes()
        markdown.write_text("synthetic sentinel", encoding="utf-8")
        parent = self.out / "regular-directory"
        parent.mkdir()
        render(self.predictions, self.out, results_md=parent / ".." / markdown.name,
               bootstrap_resamples=100)
        self.assertEqual(summary.read_bytes(), before)
        self.assertIn("Rendering contract", markdown.read_text(encoding="utf-8"))
        self.assertEqual(self.source.read_bytes(), self.before)
