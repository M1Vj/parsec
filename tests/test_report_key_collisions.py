"""Reject ambiguous report identities without changing unambiguous keys."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from parsec import report


DIRECT = (("r", "g/x", "none", 7), ("r/g", "x", "none", 7))
DISTINCT_SEEDS = (("r", "g/x", "none", 7), ("r/g", "x", "none", 8))
MISSING_ONLY = (("r", "x", "none", 7), ("r/g", "g/x", "none", 7))
ATTACK_BOUNDARY = (("r", "g", "x/a", 7), ("r", "g/x", "a", 7))


def write_cells(directory, keys):
    directory.mkdir()
    y = np.tile([0, 1], 10)
    for i, (rung, regime, attack, seed) in enumerate(keys):
        np.savez(directory / f"cell{i}.npz", y_true=y,
                 y_prob=np.where(y == 1, 0.9 - i * 0.1, 0.1 + i * 0.1),
                 rung=rung, regime=regime, attack=attack, seed=seed)


def file_bytes(directory):
    return {str(p.relative_to(directory)): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("keys", [DIRECT, DISTINCT_SEEDS, MISSING_ONLY, ATTACK_BOUNDARY],
                         ids=["present-present", "present-missing", "missing-missing", "attack-boundary"])
def test_colliding_matrix_rejected_before_metrics(tmp_path, monkeypatch, keys):
    predictions = tmp_path / "predictions"
    write_cells(predictions, keys)
    assert len(report.collect_cells(predictions)) == 2
    before = file_bytes(predictions)

    def forbidden(*args, **kwargs):
        raise AssertionError("metrics must not run for an ambiguous matrix")

    monkeypatch.setattr(report, "compute_cell_metrics", forbidden)
    out = tmp_path / "out"
    results = tmp_path / "RESULTS.md"
    with pytest.raises(report.ReportError, match="ambiguous report cell key") as error:
        report.render(predictions, out, results_md=results, bootstrap_resamples=100)
    message = str(error.value)
    assert "rename rung/regime/attack metadata" in message
    if keys == DIRECT:
        assert repr(DIRECT[0]) in message and repr(DIRECT[1]) in message
        assert "cell0.npz" in message and "cell1.npz" in message
    elif keys == DISTINCT_SEEDS:
        assert "cell0.npz" in message and "missing cell" in message
    elif keys == MISSING_ONLY:
        assert repr(DIRECT[0]) in message and repr(DIRECT[1]) in message
        assert message.count("missing cell") == 2
    assert not out.exists() and not results.exists()
    assert file_bytes(predictions) == before


@pytest.mark.parametrize("keys", [DIRECT, DISTINCT_SEEDS, MISSING_ONLY],
                         ids=["present-present", "present-missing", "missing-missing"])
@pytest.mark.parametrize("preexisting", [False, True], ids=["new-output", "existing-output"])
def test_actual_cli_rejects_without_output_mutation(tmp_path, keys, preexisting):
    predictions = tmp_path / "predictions"
    write_cells(predictions, keys)
    out = tmp_path / "out"
    results = tmp_path / "RESULTS.md"
    if preexisting:
        (out / "figures").mkdir(parents=True)
        for name in ("summary.json", "table1.md", "figures/calibration_reliability.png",
                     "figures/selective_risk_curve.png", "keep.txt"):
            (out / name).write_bytes(b"existing bytes: " + name.encode())
        results.write_bytes(b"existing results")
    before = file_bytes(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    run = subprocess.run(
        [sys.executable, "-m", "parsec.cli", "--predictions", str(predictions),
         "--out", str(out), "--results-md", str(results),
         "--bootstrap-resamples", "100", "--quiet"],
        capture_output=True, text=True, env=env, timeout=15)
    assert run.returncode == 2
    assert "ambiguous report cell key" in run.stderr
    assert "Traceback" not in run.stderr and run.stdout == ""
    assert file_bytes(tmp_path) == before


@pytest.mark.parametrize("keys", [
    (("r", "g", "none", 7), ("r", "g", "other", 7)),
    (("r/g", "x", "none", 7), ("r/g", "x", "other", 7)),
    (("r", "g/x", "none", 7), ("r", "g/x", "other", 7)),
    (("r", "g", "x/a", 7), ("r", "g", "x%2Fa", 7)),
    (("r%2Fg", "x", "none", 7), ("r/g", "x", "none", 7)),
], ids=["ordinary", "slash-rung", "slash-regime", "slash-percent-attack", "literal-percent"])
def test_unambiguous_metadata_keeps_original_labels(tmp_path, monkeypatch, keys):
    predictions = tmp_path / "predictions"
    write_cells(predictions, keys)
    # Exercise the built-in renderer without optional plotting dependencies.
    monkeypatch.setattr(report, "_has_matplotlib", lambda: False)
    summary = report.render(predictions, tmp_path / "out", bootstrap_resamples=100)
    expected = {report.key_str(key) for key in keys}
    assert summary["contract"] == "parsec-report-v1"
    assert set(summary["cells"]) == expected
    assert {item["key"] for item in summary["inputs"]} == expected
    assert summary["missing_cells"] == []
    assert summary["figures"]["calibration_reliability"]["cell"] in expected
    group = sorted(keys)[0][:2]
    assert summary["figures"]["selective_risk_curve"]["group"] == "/".join(group)


def test_group_collision_implies_full_matrix_collision():
    """Common attack/seed axes make a group collision a full-key collision."""
    for attack in ("none", "a/b", "%2F"):
        for seed in (0, 7, 123):
            left = ("r", "g/x", attack, seed)
            right = ("r/g", "x", attack, seed)
            assert "/".join(left[:2]) == "/".join(right[:2])
            assert report.key_str(left) == report.key_str(right)


def test_true_tuple_duplicates_keep_existing_error(tmp_path):
    predictions = tmp_path / "predictions"
    write_cells(predictions, (DIRECT[0], DIRECT[0]))
    with pytest.raises(report.ReportError, match="duplicate cell key") as error:
        report.render(predictions, tmp_path / "out", bootstrap_resamples=100)
    assert "cell0.npz" in str(error.value) and "cell1.npz" in str(error.value)
    assert not (tmp_path / "out").exists()
