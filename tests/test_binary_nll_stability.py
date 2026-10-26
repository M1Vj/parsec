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


@pytest.mark.parametrize(
    "logits, labels, expected",
    [
        ([1e308, 1e308], [0, 0], 1e308),
        ([1e308] * 3, [0] * 3, 1e308),
        ([np.finfo(float).max] * 3, [0] * 3, np.finfo(float).max),
        ([-np.finfo(float).max] * 3, [1] * 3, np.finfo(float).max),
        ([1e308, -1e308, 40.0, -40.0], [0, 1, 1, 0], 5e307),
        ([1e308, 1e308, 1e308, -745.0], [0] * 4, 7.5e307),
        ([np.finfo(float).max] * 2 + [-np.finfo(float).max] * 2,
         [0, 0, 0, 1], np.finfo(float).max * 0.75),
    ],
)
def test_binary_nll_mean_of_extreme_finite_losses_is_finite(logits, labels, expected):
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        actual = nll_loss(logits, labels)
    assert math.isfinite(actual)
    assert actual == pytest.approx(expected, rel=2e-15, abs=0.0)


@pytest.mark.parametrize("size", [3, 7, 11, 16, 20, 101])
@pytest.mark.parametrize("direction", [-np.inf, None, np.inf])
def test_binary_nll_mean_at_sum_overflow_boundary(size, direction):
    # max / size can round upward: a strict maximum-based threshold
    # test is not enough to predict whether NumPy's reduction overflows.
    value = np.finfo(float).max / size
    if direction is not None:
        value = np.nextafter(value, direction)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        actual = nll_loss(np.full(size, value), np.zeros(size, dtype=int))
    assert math.isfinite(actual)
    assert actual == pytest.approx(value, rel=2e-15, abs=0.0)


@pytest.mark.parametrize("size", [1, 3, 16, 101])
def test_binary_nll_nonoverflowing_mean_is_unchanged(size):
    logits = np.linspace(-40.0, 40.0, size)
    labels = np.arange(size) % 2
    expected = np.logaddexp(0.0, np.where(labels == 1, -logits, logits)).mean()
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        actual = nll_loss(logits, labels)
    assert actual == expected


@pytest.mark.parametrize(
    "signed_logits",
    [[-744.0] * 3, [-745.0] * 5, [-744.0, -745.0, -745.0], [-710.0, -720.0, -745.0]],
)
@pytest.mark.parametrize("label", [0, 1])
def test_binary_nll_subnormal_mean_is_unchanged(signed_logits, label):
    signed_logits = np.asarray(signed_logits)
    logits = -signed_logits if label else signed_logits
    expected = np.logaddexp(0.0, signed_logits).mean()
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        actual = nll_loss(logits, np.full(logits.size, label))
    assert 0.0 < expected < np.finfo(float).tiny
    assert actual == expected


def test_binary_nll_empty_input_behavior_is_unchanged():
    with pytest.warns(RuntimeWarning) as caught:
        actual = nll_loss([], [])
    assert math.isnan(actual)
    assert any("Mean of empty slice" in str(w.message) for w in caught)


@pytest.mark.parametrize(
    "logits, labels, expected",
    [
        ([np.inf], [0], np.inf),
        ([-np.inf], [1], np.inf),
        ([np.inf], [1], 0.0),
        ([-np.inf], [0], 0.0),
        ([1e308, 1e308, np.inf], [0, 0, 0], np.inf),
        ([np.nan], [0], np.nan),
        ([1e308, 1e308, np.nan], [0, 0, 0], np.nan),
    ],
)
def test_binary_nll_nonfinite_input_results_are_unchanged(logits, labels, expected):
    with np.errstate(invalid="ignore", over="ignore"):
        actual = nll_loss(logits, labels)
    if math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert actual == expected


def test_binary_nll_restores_callers_error_settings():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        before = np.geterr()
        assert nll_loss([1e308, 1e308], [0, 0]) == 1e308
        assert np.geterr() == before


def test_binary_nll_keeps_callers_invalid_error_policy():
    with np.errstate(invalid="raise"):
        with pytest.raises(FloatingPointError, match="invalid value"):
            nll_loss([np.nan], [0])


@pytest.mark.parametrize("nonfinite", [np.inf, np.nan])
def test_binary_nll_nonfinite_mean_keeps_callers_overflow_error_policy(nonfinite):
    with np.errstate(over="raise", invalid="ignore"):
        with pytest.raises(FloatingPointError, match="overflow"):
            nll_loss([1e308, 1e308, nonfinite], [0, 0, 0])


@pytest.mark.parametrize("nonfinite", [np.inf, np.nan])
def test_binary_nll_nonfinite_mean_keeps_callers_overflow_warning_policy(nonfinite):
    with np.errstate(over="warn", invalid="ignore"):
        with pytest.warns(RuntimeWarning, match="overflow") as caught:
            nll_loss([1e308, 1e308, nonfinite], [0, 0, 0])
    assert len(caught) == 1


def test_binary_nll_empty_input_keeps_callers_invalid_error_policy():
    with np.errstate(invalid="raise"):
        with pytest.warns(RuntimeWarning, match="Mean of empty slice") as caught:
            with pytest.raises(FloatingPointError, match="invalid value"):
                nll_loss([], [])
    assert len(caught) == 1
