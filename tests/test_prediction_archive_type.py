"""Reject standalone NPY content before treating it as a prediction archive."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from parsec.report import ReportError, load_cell


@pytest.mark.parametrize("array", [np.array(0.5), np.array([0.1, 0.9]), np.zeros((2, 2))])
def test_load_cell_rejects_npy_content_despite_npz_suffix(tmp_path, array):
    path = tmp_path / "r0__frozen__none__seed7.npz"
    with path.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    before = path.read_bytes()
    with pytest.raises(ReportError) as error:
        load_cell(path)
    assert path.name in str(error.value)
    assert ".npz archive" in str(error.value)
    assert path.read_bytes() == before


def test_actual_cli_rejects_npy_content_without_traceback_or_outputs(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    path = predictions / "r0__frozen__none__seed7.npz"
    with path.open("wb") as stream:
        np.save(stream, np.array([0.1, 0.9]), allow_pickle=False)
    output = tmp_path / "output"
    results_md = tmp_path / "RESULTS.md"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    process = subprocess.run(
        [sys.executable, "-m", "parsec.cli", "--predictions", str(predictions),
         "--out", str(output), "--results-md", str(results_md), "--quiet"],
        capture_output=True, text=True, env=environment, timeout=15,
    )
    assert process.returncode == 2
    assert process.stdout == ""
    assert path.name in process.stderr
    assert ".npz archive" in process.stderr
    assert "Traceback" not in process.stderr
    assert not output.exists()
    assert not results_md.exists()


@pytest.mark.parametrize("save", [np.savez, np.savez_compressed])
def test_real_archives_still_load_and_close(tmp_path, monkeypatch, save):
    path = tmp_path / "r0__frozen__none__seed7.npz"
    save(path, y_true=np.array([0, 1]), y_prob=np.array([0.1, 0.9]))
    opened = []
    original_load = np.load

    def tracking_load(*args, **kwargs):
        archive = original_load(*args, **kwargs)
        opened.append(archive)
        return archive

    monkeypatch.setattr(np, "load", tracking_load)
    cell = load_cell(path)
    assert cell["key"] == ("r0", "frozen", "none", 7)
    np.testing.assert_array_equal(cell["y_true"], [0, 1])
    np.testing.assert_array_equal(cell["y_prob"], [0.1, 0.9])
    assert len(opened) == 1
    assert opened[0].zip is None


def test_invalid_real_archive_still_reports_missing_array_and_closes(tmp_path, monkeypatch):
    path = tmp_path / "r0__frozen__none__seed7.npz"
    np.savez(path, y_prob=np.array([0.1, 0.9]))
    opened = []
    original_load = np.load

    def tracking_load(*args, **kwargs):
        archive = original_load(*args, **kwargs)
        opened.append(archive)
        return archive

    monkeypatch.setattr(np, "load", tracking_load)
    with pytest.raises(ReportError, match="missing required array 'y_true'"):
        load_cell(path)
    assert len(opened) == 1
    assert opened[0].zip is None
