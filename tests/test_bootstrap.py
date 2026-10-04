import numpy as np
import pytest

from parsec.bootstrap import bootstrap_ci, bootstrap_ci_metric


def _data(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < 0.4).astype(int)
    p = np.clip(np.where(y == 1, rng.normal(0.7, 0.15, n), rng.normal(0.3, 0.15, n)), 0.01, 0.99)
    return y, p


def test_ci_contains_point_estimate_for_brier():
    y, p = _data()
    out = bootstrap_ci_metric(y, p, "brier", seed=0)
    assert out["lo"] <= out["point"] <= out["hi"]
    assert out["lo"] < out["hi"] and out["n_resamples"] == 2000 and out["n_usable"] == 2000


def test_ci_contains_point_for_ece_and_auprc():
    y, p = _data()
    for metric in ("ece", "auprc", "auroc"):
        out = bootstrap_ci_metric(y, p, metric, seed=0)
        assert out["lo"] <= out["point"] <= out["hi"], metric


def test_ci_for_selective_risk_at_fpr():
    y, p = _data()
    out = bootstrap_ci_metric(y, p, "risk_at_fpr", target_fpr=0.01, seed=0)
    assert out["lo"] <= out["point"] <= out["hi"]
    assert out["target_fpr"] == 0.01


def test_degenerate_statistic_gives_zero_width_ci():
    x = np.ones(200)
    out = bootstrap_ci(lambda a: float(a.mean()), (x,), seed=0)
    assert out["lo"] == out["hi"] == 1.0


def test_same_seed_reproduces_interval():
    y, p = _data()
    a = bootstrap_ci_metric(y, p, "brier", seed=123)
    b = bootstrap_ci_metric(y, p, "brier", seed=123)
    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"])


def test_unknown_metric_rejected():
    y, p = _data()
    with pytest.raises(ValueError):
        bootstrap_ci_metric(y, p, "accuracy")
