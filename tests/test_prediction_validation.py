"""Read-only prediction preflight uses the reporting plane's input contract."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from parsec import cli, report
from test_report import make_pred
from test_report_key_collisions import (
    ATTACK_BOUNDARY, DIRECT, DISTINCT_SEEDS, MISSING_ONLY, write_cells,
)


def snapshot(directory):
    return {str(p.relative_to(directory)): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


def forbid(*args, **kwargs):
    raise AssertionError("preflight must not compute metrics, render, fit, or invoke git")


def test_inventory_is_sorted_json_safe_and_counts_rows_not_unique_examples(tmp_path, monkeypatch):
    pred = tmp_path / "pred"
    pred.mkdir()
    y = np.array([0, 1, 1])
    for seed in (10, 2):
        np.savez(pred / f"r__frozen__none__seed{seed}.npz", y_true=y, y_prob=[0.1, 0.8, 0.9])
    np.savez(pred / "r__frozen__stress__seed2.npz", y_true=[0], y_prob=[0.1])
    (pred / "notes.txt").write_text("Ignored: not a prediction archive.")
    before = snapshot(tmp_path)
    for name in ("compute_cell_metrics", "conformal_stats", "_safe_bootstrap",
                 "_git_sha", "_has_matplotlib", "_reliability_png_stdlib",
                 "_risk_curve_png_stdlib", "_reliability_png_mpl", "_risk_curve_png_mpl"):
        monkeypatch.setattr(report, name, forbid)
    monkeypatch.setattr(report._bootstrap, "bootstrap_ci_metric", forbid)
    monkeypatch.setattr(report._calibration, "fit_temperature", forbid)
    expected = {
        "contract": "parsec-validation-v1", "status": "valid",
        "validated_files": 3, "total_rows": 7,
        "cells": [
            {"file": "r__frozen__none__seed2.npz", "key": "r/frozen/none/seed2",
             "n": 3, "n_pos": 2, "n_neg": 1, "calibrated": False, "temperature": None},
            {"file": "r__frozen__none__seed10.npz", "key": "r/frozen/none/seed10",
             "n": 3, "n_pos": 2, "n_neg": 1, "calibrated": False, "temperature": None},
            {"file": "r__frozen__stress__seed2.npz", "key": "r/frozen/stress/seed2",
             "n": 1, "n_pos": 0, "n_neg": 1, "calibrated": False, "temperature": None},
        ],
        "missing_cells": ["r/frozen/stress/seed10"],
    }
    for _ in range(2):
        actual = report.validate_predictions(pred)
        assert actual == expected
        assert json.loads(json.dumps(actual, allow_nan=False)) == expected
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("logits", [False, True])
def test_loader_metadata_and_supplied_temperature_are_preserved(tmp_path, logits):
    pred = tmp_path / "pred"
    pred.mkdir()
    path = make_pred(pred / "custom.npz", rung="actual", seed=4, logits=logits)
    loaded = report.load_cell(path)
    inventory = report.validate_predictions(pred)
    cell, = inventory["cells"]
    assert cell["key"] == "actual/frozen/none/seed4"
    assert cell["calibrated"] == logits
    assert cell["temperature"] == (2.0 if logits else None)
    assert cell["n"] == loaded["y_true"].size
    assert cell["n_pos"] == np.sum(loaded["y_true"])
    assert cell["n_neg"] + cell["n_pos"] == cell["n"]


@pytest.mark.parametrize("keys", [DIRECT, DISTINCT_SEEDS, MISSING_ONLY, ATTACK_BOUNDARY,
                                  (DIRECT[0], DIRECT[0])])
def test_preflight_and_render_reject_same_duplicate_or_ambiguous_keys(tmp_path, monkeypatch, keys):
    pred = tmp_path / "pred"
    write_cells(pred, keys)
    before = snapshot(tmp_path)
    monkeypatch.setattr(report, "compute_cell_metrics", forbid)
    with pytest.raises(report.ReportError) as first:
        report.validate_predictions(pred)
    with pytest.raises(report.ReportError) as second:
        report.render(pred, tmp_path / "out", bootstrap_resamples=100)
    assert str(first.value) == str(second.value)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("corrupt", ["nan", "oor", "no_yprob", "len"])
def test_preflight_and_render_reject_same_bad_arrays(tmp_path, corrupt):
    pred = tmp_path / "pred"
    pred.mkdir()
    make_pred(pred / "rung0__frozen__none__seed7.npz", corrupt=corrupt)
    before = snapshot(tmp_path)
    with pytest.raises(report.ReportError) as first:
        report.validate_predictions(pred)
    with pytest.raises(report.ReportError) as second:
        report.render(pred, tmp_path / "out", bootstrap_resamples=100)
    assert str(first.value) == str(second.value)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("kind", ["missing", "file", "empty", "npy", "object", "temperature"])
def test_invalid_inputs_fail_cleanly_without_stdout_or_writes(tmp_path, capsys, kind):
    pred = tmp_path / "pred"
    if kind == "file":
        pred.write_text("not a directory")
    elif kind != "missing":
        pred.mkdir()
        path = pred / "r__g__none__seed7.npz"
        if kind == "npy":
            with path.open("wb") as stream:
                np.save(stream, [0.1, 0.9], allow_pickle=False)
        elif kind == "object":
            np.savez(path, y_true=np.array(["a"], dtype=object), y_prob=[0.1])
        elif kind == "temperature":
            np.savez(path, y_true=[0, 1], logits=[-1, 1], temperature=np.nan)
    before = snapshot(tmp_path)
    assert cli.main(["--predictions", str(pred), "--validate-only", "--quiet"]) == 2
    result = capsys.readouterr()
    assert result.out == "" and "parsec-report: error:" in result.err
    assert "Traceback" not in result.err
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("extra", [
    ["--out", "output"], ["--results-md", "RESULTS.md"],
    ["--bootstrap-resamples", "100"], ["--bootstrap-resamples", "2000"],
])
def test_render_options_rejected_in_preflight_before_loading(tmp_path, capsys, monkeypatch, extra):
    monkeypatch.setattr(cli, "validate_predictions", forbid)
    before = snapshot(tmp_path)
    with pytest.raises(SystemExit) as error:
        cli.main(["--predictions", str(tmp_path), "--validate-only", *extra])
    assert error.value.code == 2
    assert capsys.readouterr().out == ""
    assert snapshot(tmp_path) == before


def test_output_remains_required_for_rendering(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--predictions", "predictions"])
    assert error.value.code == 2
    assert "--out" in capsys.readouterr().err


@pytest.mark.parametrize("quiet", [False, True])
def test_actual_cli_preflight_is_deterministic_and_read_only(tmp_path, quiet):
    pred = tmp_path / "pred"
    pred.mkdir()
    np.savez(pred / "r__g__none__seed7.npz", y_true=[0, 1], y_prob=[0.1, 0.9])
    before = snapshot(tmp_path)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [
        str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH")]))
    command = [sys.executable, "-m", "parsec.cli", "--predictions", str(pred), "--validate-only"]
    if quiet:
        command.append("--quiet")
    outputs = []
    for _ in range(2):
        process = subprocess.run(command, cwd=tmp_path, env=env, text=True,
                                 capture_output=True, timeout=15)
        assert process.returncode == 0, process.stderr
        assert process.stderr == ""
        outputs.append(process.stdout)
        if quiet:
            assert process.stdout == ""
        else:
            assert json.loads(process.stdout) == report.validate_predictions(pred)
        assert snapshot(tmp_path) == before
    assert outputs[0] == outputs[1]
