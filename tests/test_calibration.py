import numpy as np
import pytest

from parsec.calibration import (
    apply_temperature,
    calibrated_proba,
    fit_temperature,
    nll_loss,
    sigmoid,
    softmax,
)


def test_softmax_rows_sum_to_one():
    z = np.array([[1.0, 2.0, 3.0], [-1000.0, 0.0, 1000.0]])
    p = softmax(z)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[1, 2] > 0.999


def test_sigmoid_extremes_without_overflow():
    assert np.allclose(sigmoid(np.array([-1000.0, 0.0, 1000.0])), [0.0, 0.5, 1.0])


def test_temperature_one_is_identity():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(50, 3))
    assert np.allclose(calibrated_proba(z, 1.0), softmax(z))
    assert np.array_equal(apply_temperature(z, 1.0), z)


def test_fit_temperature_repairs_overconfidence():
    rng = np.random.default_rng(1)
    logits = rng.normal(scale=6.0, size=(4000, 2))  # wildly overconfident
    labels = logits.argmax(axis=1)
    flip = rng.uniform(size=4000) < 0.3  # 30% label noise -> true miscalibration
    labels = np.where(flip, 1 - labels, labels)
    fit = fit_temperature(logits, labels)
    assert fit["temperature"] > 1.0
    assert fit["nll_after"] < fit["nll_before"] - 1e-6
    assert fit["converged"]


def test_fit_temperature_sharpens_underconfidence():
    rng = np.random.default_rng(2)
    logits = rng.normal(scale=0.05, size=(4000, 2))  # near-uniform, underconfident
    labels = (rng.uniform(size=4000) < 0.9).astype(int)
    logits[:, 1] += np.where(labels == 1, 0.4, -0.4)
    fit = fit_temperature(logits, labels)
    assert fit["temperature"] < 1.0
    assert fit["nll_after"] <= fit["nll_before"]


def test_fit_temperature_binary_logits():
    rng = np.random.default_rng(3)
    z = rng.normal(scale=4.0, size=3000)
    y = (rng.uniform(size=3000) < 1.0 / (1.0 + np.exp(-z / 2.0))).astype(int)
    fit = fit_temperature(z, y)
    assert fit["temperature"] > 1.2
    assert fit["nll_after"] < fit["nll_before"]


def test_invalid_temperature_rejected():
    with pytest.raises(ValueError):
        apply_temperature(np.array([1.0]), 0.0)
    with pytest.raises(ValueError):
        apply_temperature(np.array([1.0]), -2.0)


def test_nll_validates_shapes():
    with pytest.raises(ValueError):
        nll_loss(np.zeros((4, 2)), np.array([0, 1, 2]))
