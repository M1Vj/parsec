"""Exercise successful module entrypoint rendering outside the source directory."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("quiet", [False, True])
def test_cli_process_renders_boundary_scores_deterministically(tmp_path, quiet):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    archive = predictions / "r0__frozen__none__seed7.npz"
    # Repeated endpoint scores exercise ties and inclusive probability bounds.
    labels = np.tile([0, 1], 40)
    np.savez(archive, y_true=labels, y_prob=labels.astype(float))
    original = archive.read_bytes()
    output = tmp_path / "output"
    results_md = tmp_path / "RESULTS.md"
    environment = os.environ.copy()
    source = str(Path(__file__).resolve().parents[1] / "src")
    # Retain caller guards/instrumentation rather than discarding PYTHONPATH.
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [source, environment.get("PYTHONPATH")]))
    command = [sys.executable, "-m", "parsec.cli", "--predictions", str(predictions),
               "--out", str(output), "--results-md", str(results_md),
               "--bootstrap-resamples", "100"]
    if quiet:
        command.append("--quiet")
    artifacts = [output / "summary.json", output / "table1.md", results_md,
                 output / "figures/calibration_reliability.png",
                 output / "figures/selective_risk_curve.png"]
    snapshots = []
    for _ in range(2):
        process = subprocess.run(command, cwd=tmp_path, env=environment,
                                 capture_output=True, text=True, timeout=60)
        assert process.returncode == 0, process.stderr
        assert "Traceback" not in process.stderr
        if quiet:
            assert process.stdout == ""
        else:
            assert "rendered 1 cell(s)" in process.stdout
            assert "wrote" in process.stdout
        snapshots.append([path.read_bytes() for path in artifacts])
        if len(snapshots) == 1:
            # A successful no-op rerun must not pass by leaving old outputs.
            for path in artifacts:
                path.unlink()
    assert snapshots[0] == snapshots[1]
    assert archive.read_bytes() == original
    summary = json.loads(artifacts[0].read_text())
    cell = summary["cells"]["r0/frozen/none/seed7"]
    assert cell["n"] == 80
    assert cell["n_pos"] == 40
    assert cell["auroc"] == pytest.approx(1.0)
    assert cell["auprc"] == pytest.approx(1.0)
    assert sum(cell["calibration_table"]["counts"]) == 80
    assert summary["missing_cells"] == []
    assert summary["inputs"][0]["sha256"] == hashlib.sha256(original).hexdigest()
    for path in artifacts[-2:]:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "Rendering contract" in results_md.read_text()
