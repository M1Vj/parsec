"""Exercise both conformal report consumers without running real experiments."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from parsec import conformal
from parsec.report import conformal_stats, render


def reject_nonstandard_constant(value):
    raise AssertionError(f"Non-standard JSON constant: {value}")


def test_small_cell_unbounded_conformal_stats_are_json_safe():
    result = conformal_stats(np.array([0, 1, 0, 1]),
                             np.array([0.2, 0.8, 0.3, 0.7]), 0.1, 11)
    assert result == {"tau": None, "tau_unbounded": True, "coverage": 1.0,
                      "mean_set_size": 2.0, "abstention_rate": 1.0,
                      "n_cal": 2, "n_test": 2, "status": "ok"}
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_finite_conformal_stats_keep_numeric_tau_and_existing_fields():
    result = conformal_stats(np.array([0, 1] * 10), np.array([0.25, 0.75] * 10),
                             0.1, 11)
    assert result == {"tau": 0.25, "coverage": 1.0, "mean_set_size": 1.0,
                      "abstention_rate": 0.0, "n_cal": 10, "n_test": 10,
                      "status": "ok"}


def test_skipped_conformal_stats_remain_distinct_from_unbounded():
    result = conformal_stats(np.array([0, 1]), np.array([0.2, 0.8]), 0.1, 11)
    assert result["status"] == "n=2 < 4, skipped"
    assert np.isnan(result["tau"])
    assert "tau_unbounded" not in result


def test_render_small_cell_writes_strict_json_and_full_abstention(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    # Eight calibration rows still require an unbounded 90% threshold.
    # Sixteen balanced rows avoid unrelated single-class bootstrap failures.
    np.savez(pred / "synthetic__boundary__none__seed11.npz",
             y_true=np.array([0, 1] * 8), y_prob=np.array([0.25, 0.75] * 8))
    out = tmp_path / "out"
    summary = render(pred, out, bootstrap_resamples=100)
    serialized = (out / "summary.json").read_text()
    parsed = json.loads(serialized, parse_constant=reject_nonstandard_constant)
    assert json.loads(json.dumps(summary, allow_nan=False)) == parsed
    result = parsed["cells"]["synthetic/boundary/none/seed11"]["conformal"]
    assert result["tau"] is None and result["tau_unbounded"] is True
    assert result["coverage"] == 1.0
    assert result["mean_set_size"] == 2.0
    assert result["abstention_rate"] == 1.0
    table = (out / "table1.md").read_text()
    row = next(line for line in table.splitlines() if line.startswith("| synthetic"))
    assert row.split("|")[-2].strip() == "1.0000"
    for name in ("calibration_reliability", "selective_risk_curve"):
        assert (out / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("n_cal,unbounded", [(2, True), (10, False)])
def test_experiment_conformal_object_uses_same_json_sentinel(n_cal, unbounded):
    # The experiment driver reads real results at module scope. Execute only
    # its reviewed, self-contained conformal assignments on synthetic inputs.
    # Do not import/run the driver or touch its stored results.
    path = Path(__file__).resolve().parents[1] / "experiments" / "compute_metrics.py"
    tree = ast.parse(path.read_text())
    twocol = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "twocol")
    run_loop = next(node for node in tree.body if isinstance(node, ast.For))
    names = {"tau", "ye", "pe", "sets", "conf"}
    assignments = [node for node in run_loop.body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in names]
    assert [node.targets[0].id for node in assignments] == ["tau", "ye", "pe", "sets", "conf"]
    namespace = {"np": np, "CF": conformal,
                 "pc": np.array([0.25, 0.75] * (n_cal // 2)),
                 "yc": np.array([0, 1] * (n_cal // 2)),
                 "ev": [{"y": 0, "p": 0.25}, {"y": 1, "p": 0.75}]}
    module = ast.Module(body=[twocol, *assignments], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    result = namespace["conf"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["marginal_coverage"] == 1.0
    if unbounded:
        assert result["tau"] is None and result["tau_unbounded"] is True
        assert result["mean_set_size"] == 2.0
        assert result["abstention_rate"] == 1.0
    else:
        assert result["tau"] == 0.25 and "tau_unbounded" not in result
        assert result["mean_set_size"] == 1.0
        assert result["abstention_rate"] == 0.0
