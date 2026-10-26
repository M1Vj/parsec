"""Binary logit-loss regressions, without models or external data."""

import math

import numpy as np
import pytest

from parsec.calibration import fit_temperature, nll_loss


@pytest.mark.parametrize("logit", [-1000.0, -40.0, 0.0, 40.0, 1000.0])
@pytest.mark.parametrize("label", [0, 1])
def test_saturated_binary_nll_matches_stable_scalar_formula(logit, label):
    signed = -logit if label else logit
    expected = max(signed, 0.0) + math.log1p(math.exp(-abs(signed)))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        actual = nll_loss([logit], [label])
    assert math.isfinite(actual)
    assert actual == pytest.approx(expected, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("dtype", [bool, np.int64, np.float64])
def test_binary_nll_preserves_accepted_label_types_and_batch_mean(dtype):
    logits = np.array([40.0, -40.0, 1000.0, -1000.0])
    labels = np.array([1, 0, 0, 1], dtype=dtype)
    assert nll_loss(logits, labels) == pytest.approx(500.0)


def test_binary_nll_preserves_ordinary_probability_loss():
    logits = np.linspace(-8.0, 8.0, 81)
    labels = (np.arange(logits.size) % 2).astype(int)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    expected = -(labels * np.log(probabilities) + (1 - labels) * np.log1p(-probabilities)).mean()
    assert nll_loss(logits, labels) == pytest.approx(expected, rel=1e-12)


def test_temperature_fit_on_saturated_binary_logits_stays_auditable():
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = fit_temperature([40.0, -40.0], [1, 0])
    for key in ("temperature", "nll_before", "nll_after", "nll_improvement"):
        assert math.isfinite(result[key])
    assert result["temperature"] < 1.0
    assert result["nll_after"] <= result["nll_before"]
    assert result["converged"]


def test_temperature_fit_on_saturated_wrong_predictions_softens():
    result = fit_temperature([1000.0, -1000.0], [0, 1])
    assert result["nll_before"] == pytest.approx(1000.0)
    assert result["temperature"] > 1.0
    assert result["nll_after"] < result["nll_before"]
    assert result["converged"]


def test_multiclass_branch_is_unchanged():
    logits = np.array([[2.0, 0.0], [0.0, 2.0]])
    assert nll_loss(logits, [0, 1]) == pytest.approx(math.log1p(math.exp(-2.0)))
