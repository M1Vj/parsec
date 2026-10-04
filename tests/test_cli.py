"""Tests for the parsec-report CLI: exit codes, messages, artifacts."""

import numpy as np

from parsec.cli import main
from test_report import make_pred


def test_cli_end_to_end_with_results_md(tmp_path, capsys):
    pred = tmp_path / "pred"
    pred.mkdir()
    make_pred(pred / "rung0__frozen__none__seed7.npz")
    make_pred(pred / "rung0__frozen__paraphrase__seed7.npz", attack="paraphrase",
              shift=0.15, rng_seed=8)
    out = tmp_path / "out"
    md = tmp_path / "RESULTS.md"
    rc = main(["--predictions", str(pred), "--out", str(out),
               "--results-md", str(md), "--bootstrap-resamples", "100"])
    assert rc == 0
    assert (out / "table1.md").exists()
    assert (out / "summary.json").exists()
    assert (out / "figures" / "calibration_reliability.png").exists()
    doc = md.read_text()
    assert "Rendering contract" in doc and "rung0" in doc
    out_text = capsys.readouterr().out
    assert "rendered 2 cell" in out_text


def test_cli_missing_dir_is_clean_error(tmp_path, capsys):
    rc = main(["--predictions", str(tmp_path / "nope"), "--out", str(tmp_path / "o")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and "nope" in err


def test_cli_empty_dir_is_clean_error(tmp_path, capsys):
    pred = tmp_path / "pred"
    pred.mkdir()
    rc = main(["--predictions", str(pred), "--out", str(tmp_path / "o")])
    assert rc == 2
    assert "Traceback" not in capsys.readouterr().err


def test_cli_bad_file_names_offending_file(tmp_path, capsys):
    pred = tmp_path / "pred"
    pred.mkdir()
    name = "rung0__frozen__none__seed7.npz"
    make_pred(pred / name, corrupt="oor")
    rc = main(["--predictions", str(pred), "--out", str(tmp_path / "o"),
               "--bootstrap-resamples", "100"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and name in err


def test_cli_rejects_small_bootstrap_budget(tmp_path, capsys):
    pred = tmp_path / "pred"
    pred.mkdir()
    make_pred(pred / "rung0__frozen__none__seed7.npz")
    rc = main(["--predictions", str(pred), "--out", str(tmp_path / "o"),
               "--bootstrap-resamples", "50"])
    assert rc == 2
    assert "Traceback" not in capsys.readouterr().err
