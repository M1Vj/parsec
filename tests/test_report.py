"""Tests for parsec.report: deterministic rendering from seeded fixtures.

Every test builds its own synthetic prediction files with fixed seeds, so the
numbers asserted here are real computed outputs, never placeholders.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from parsec.calibration import calibrated_proba
from parsec.metrics import calibration_table
from parsec.report import ReportError, load_cell, render

R = {"bootstrap_resamples": 200}  # fast; the 2000 default is covered once below
N = 400


def make_pred(path: Path, rung="rung0", regime="frozen", attack="none",
              seed=7, n=N, rng_seed=0, shift=0.0,
              with_meta=True, logits=False, corrupt=None):
    """Write one synthetic prediction file.

    Positive examples score near 0.7, negatives near 0.3; ``shift`` moves both
    means toward 0.5 (a worse head, e.g. under paraphrase). ``corrupt`` names
    a failure mode to inject: nan / oor (out of range) / no_yprob / len.
    """
    rng = np.random.default_rng(rng_seed)
    y = (rng.uniform(size=n) < 0.5).astype(int)
    p = np.where(y == 1,
                 rng.normal(0.7 - shift, 0.15, n),
                 rng.normal(0.3 + shift, 0.15, n))
    p = np.clip(p, 0.01, 0.99)
    if corrupt == "nan":
        p[3] = np.nan
    elif corrupt == "oor":
        p[5] = 1.5
    payload = {"y_true": y}
    if corrupt != "no_yprob":
        payload["y_prob"] = p[: n - 10] if corrupt == "len" else p
    if with_meta:
        payload.update({"rung": np.array(rung), "regime": np.array(regime),
                        "attack": np.array(attack), "seed": np.array(seed)})
    if logits:
        z = rng.normal(0.0, 1.5, n)
        t = 2.0
        payload["logits"] = z
        payload["temperature"] = np.array(t)
        payload["y_prob"] = calibrated_proba(z, t)
    np.savez(path, **payload)
    return path


def four_cells(pred_dir: Path, **kw):
    files = []
    combos = [("none", 7, 0.0), ("none", 8, 0.0),
              ("paraphrase", 7, 0.15), ("paraphrase", 8, 0.15)]
    for attack, seed, shift in combos:
        name = f"rung0__frozen__{attack}__seed{seed}.npz"
        files.append(make_pred(pred_dir / name, attack=attack, seed=seed,
                               shift=shift, rng_seed=1000 + seed, **kw))
    return files


def test_render_produces_all_artifacts(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    four_cells(pred)
    out = tmp_path / "out"
    summary = render(pred, out, **R)
    for rel in ("table1.md", "summary.json",
                "figures/calibration_reliability.png",
                "figures/selective_risk_curve.png"):
        assert (out / rel).exists(), rel
    for rel in ("figures/calibration_reliability.png",
                "figures/selective_risk_curve.png"):
        assert (out / rel).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", rel
    table = (out / "table1.md").read_text()
    assert "| not_run" not in table  # complete matrix: no refused data cell
    # (the notes legend always documents the not_run token itself)
    assert re.search(r"\d\.\d{4}", table), "table must carry real numbers"
    assert len(summary["cells"]) == 4
    assert summary["missing_cells"] == []
    assert summary["params"]["n_bins"] == 15
    assert summary["params"]["bootstrap_resamples"] == 200
    for inp in summary["inputs"]:
        assert len(inp["sha256"]) == 64
    assert "git_sha" in summary["versions"]
    assert summary["versions"]["figure_backend"] in ("stdlib", "matplotlib")


def test_deterministic_across_two_runs(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    four_cells(pred)
    a = tmp_path / "a"
    b = tmp_path / "b"
    render(pred, a, **R)
    render(pred, b, **R)
    for rel in ("table1.md", "summary.json",
                "figures/calibration_reliability.png",
                "figures/selective_risk_curve.png"):
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel


def test_bin_counts_sum_to_sample_count(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    (f,) = [four_cells(pred)[0]]
    cell = load_cell(f)
    key, y, p = cell["key"], cell["y_true"], cell["y_prob"]
    tab = calibration_table(y, p, n_bins=15, strategy="equal-width")
    assert int(tab["counts"].sum()) == tab["n"] == y.shape[0]
    out = tmp_path / "out"
    summary = render(pred, out, **R)
    cell = summary["cells"]["rung0/frozen/none/seed7"]
    cal = cell["calibration_table"]
    assert sum(cal["counts"]) == cell["n"]


def test_missing_cell_renders_not_run_never_claims_metrics(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    four_cells(pred)
    (pred / "rung0__frozen__paraphrase__seed8.npz").unlink()
    out = tmp_path / "out"
    summary = render(pred, out, **R)
    assert summary["missing_cells"] == ["rung0/frozen/paraphrase/seed8"]
    table = (out / "table1.md").read_text()
    row = next(line for line in table.splitlines() if "paraphrase" in line and "seed8" in line)
    assert row.count("not_run") == 10, row  # every metric cell refused
    assert "no prediction file for that (rung, regime, attack, seed)" in table


def test_filename_key_without_metadata(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    make_pred(pred / "r0__fr__none__seed7.npz", with_meta=False)
    cell = load_cell(pred / "r0__fr__none__seed7.npz")
    assert cell["key"] == ("r0", "fr", "none", 7)
    # No metadata path: key came from the filename (temperature absent).
    assert cell["temperature"] is None and cell["calibrated"] is False


def test_duplicate_keys_rejected_naming_both_files(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    make_pred(pred / "aaa.npz", rung="r", regime="g", attack="a", seed=1)
    make_pred(pred / "zzz.npz", rung="r", regime="g", attack="a", seed=1)
    with pytest.raises(ReportError, match="aaa.npz"):
        render(pred, tmp_path / "out", **R)
    try:
        render(pred, tmp_path / "out", **R)
    except ReportError as exc:
        assert "zzz.npz" in str(exc) and "r/g/a/seed1" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ReportError")


def test_incomplete_metadata_rejected(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    p = pred / "rung0__frozen__none__seed7.npz"
    make_pred(p)
    z = dict(np.load(p, allow_pickle=False))
    del z["regime"]
    np.savez(p, **z)
    with pytest.raises(ReportError, match="incomplete embedded"):
        load_cell(p)


@pytest.mark.parametrize("corrupt", ["nan", "oor", "no_yprob", "len"])
def test_malformed_files_rejected_with_file_and_key(tmp_path, corrupt):
    pred = tmp_path / "pred"
    pred.mkdir()
    name = "rung0__frozen__none__seed7.npz"
    make_pred(pred / name, corrupt=corrupt)
    with pytest.raises(ReportError) as excinfo:
        load_cell(pred / name)
    msg = str(excinfo.value)
    assert name in msg and "rung0/frozen/none/seed7" in msg


def test_temperature_path_applies_without_fitting(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    make_pred(pred / "rung0__frozen__none__seed7.npz", logits=True)
    cell = load_cell(pred / "rung0__frozen__none__seed7.npz")
    assert cell["calibrated"] is True and cell["temperature"] == 2.0
    out = tmp_path / "out"
    summary = render(pred, out, **R)
    (inp,) = summary["inputs"]
    assert inp["temperature"] == 2.0 and inp["calibrated"] is True
    # The reporting plane must never fit temperatures; application only.
    # (Docstrings may name the forbidden call; what matters is no call.)
    root = Path(__file__).resolve().parents[1] / "src" / "parsec"
    for mod in ("report.py", "cli.py"):
        src = (root / mod).read_text()
        assert "fit_temperature(" not in src, mod


def test_bootstrap_cis_bracket_point_estimates(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    four_cells(pred)
    summary = render(pred, tmp_path / "out", **R)
    cell = summary["cells"]["rung0/frozen/none/seed7"]
    for name in ("ece", "risk_at_fpr"):
        ci = cell["ci"][name]
        assert ci["status"] == "ok"
        assert ci["lo"] <= ci["point"] <= ci["hi"]
        assert ci["n_resamples"] == 200 and ci["seed"] == 0


def test_conformal_fields_in_unit_range(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    four_cells(pred)
    summary = render(pred, tmp_path / "out", **R)
    for key, cell in summary["cells"].items():
        conf = cell["conformal"]
        assert conf["status"] == "ok", key
        assert 0.0 <= conf["abstention_rate"] <= 1.0
        assert 0.0 <= conf["coverage"] <= 1.0
    assert summary["params"]["conformal_alpha"] == 0.1


def test_single_class_degenerate_renders_na_not_crash(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    rng = np.random.default_rng(0)
    n = 200
    np.savez(pred / "rung0__frozen__none__seed7.npz",
             y_true=np.zeros(n, dtype=int),
             y_prob=np.clip(rng.normal(0.3, 0.1, n), 0.01, 0.99),
             rung=np.array("rung0"), regime=np.array("frozen"),
             attack=np.array("none"), seed=np.array(7))
    summary = render(pred, tmp_path / "out", **R)
    cell = summary["cells"]["rung0/frozen/none/seed7"]
    assert cell["auroc"] != cell["auroc"]  # NaN recorded, not hidden
    table = (tmp_path / "out" / "table1.md").read_text()
    assert "n/a" in table


def test_stray_non_npz_files_ignored_but_empty_dir_refused(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "README.txt").write_text("not predictions")
    with pytest.raises(ReportError, match="no prediction files"):
        render(pred, tmp_path / "out", **R)


def test_default_bootstrap_2000_works_on_one_cell(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    make_pred(pred / "rung0__frozen__none__seed7.npz", n=200)
    summary = render(pred, tmp_path / "out")  # prereg default: 2000
    ci = summary["cells"]["rung0/frozen/none/seed7"]["ci"]["ece"]
    assert ci["status"] == "ok" and ci["n_resamples"] == 2000
