"""Offline regressions for probability-space saturation in multiclass NLL."""
import math

import numpy as np
import pytest

from parsec.calibration import fit_temperature, nll_loss


@pytest.mark.parametrize("margin", [-1000., -40., 0., 40., 1000.])
@pytest.mark.parametrize("label", [0, 1])
def test_two_class_nll_matches_scalar_logistic_formula(margin, label):
    signed = -margin if label else margin
    expected = max(signed, 0.) + math.log1p(math.exp(-abs(signed)))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        actual = nll_loss([[0., margin]], [label])
    assert actual == pytest.approx(expected, rel=1e-14, abs=0.)


@pytest.mark.parametrize("offset", [0., 1e6, -1e6])
def test_multiclass_loss_preserves_uncapped_batch_mean(offset):
    logits = np.array([[1000., 0., -1000.], [-1000., 1000., 0.]]) + offset
    assert nll_loss(logits, [2, 2]) == pytest.approx(1500.)


def test_large_common_offset_preserves_uniform_loss():
    assert nll_loss(np.full((3, 4), 1e308), [0, 1, 2]) == pytest.approx(math.log(4))


def test_mean_does_not_overflow_when_individual_losses_are_finite():
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        actual = nll_loss([[1e308, 0.]] * 3, [1] * 3)
    assert actual == pytest.approx(1e308)


def test_ordinary_multiclass_probability_formula_is_preserved():
    rng = np.random.default_rng(831)
    z = rng.normal(size=(100, 7))
    y = rng.integers(0, 7, size=100)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    assert nll_loss(z, y) == pytest.approx(-np.log(p[np.arange(100), y]).mean(), rel=1e-14)


def test_temperature_fit_reports_true_saturated_loss_and_improvement():
    result = fit_temperature([[1000., 0.], [0., 1000.]], [1, 0])
    assert result["converged"]
    assert result["temperature"] > 1
    assert result["nll_before"] == pytest.approx(1000.)
    assert result["nll_after"] == pytest.approx(1000. / result["temperature"])
    assert result["nll_improvement"] == pytest.approx(1000. - result["nll_after"])
