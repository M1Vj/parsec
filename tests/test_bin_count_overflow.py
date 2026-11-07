"""Integer-index bin counts must not overflow during edge construction."""
import warnings

import numpy as np
import pytest

from parsec import metrics

MODES = [
    ("table", "equal-width"), ("table", "equal-mass"),
    ("ece", "equal-width"), ("ece", "equal-mass"),
    ("classical", "equal-width"), ("classical", "equal-mass"),
    ("brier", "equal-width"),
]
Y = np.array([0, 1, 0, 1, 1, 0])
P = np.array([0.0, 0.25, 0.5, 0.5, 0.9, 1.0])


def evaluate(mode, count, y=Y, p=P):
    name, strategy = mode
    if name == "table":
        return metrics.calibration_table(y, p, n_bins=count, strategy=strategy)
    if name == "brier":
        return metrics.brier_decomposition(y, p, n_bins=count)
    return metrics.expected_calibration_error(
        y, p, n_bins=count, strategy=strategy, debias=(name == "ece")
    )


def assert_same(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(actual[key], value)
            else:
                assert actual[key] == value
    else:
        assert actual == expected


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
@pytest.mark.parametrize("array", [False, True], ids=["scalar", "zero-dimensional"])
def test_fixed_width_maximum_matches_python_count(mode, dtype, array):
    count = np.iinfo(dtype).max
    wrapped = np.array(count, dtype=dtype) if array else dtype(count)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = evaluate(mode, wrapped)
    assert_same(actual, evaluate(mode, int(count)))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("count", [1, 2, 15])
@pytest.mark.parametrize("wrap", [int, np.int8, np.uint64, lambda n: np.array(n, dtype=np.int16)])
def test_supported_ordinary_counts_match_python_count(mode, count, wrap):
    assert_same(evaluate(mode, wrap(count)), evaluate(mode, count))


@pytest.mark.parametrize("strategy", ["equal-width", "equal-mass"])
@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("array", [False, True], ids=["scalar", "zero-dimensional"])
def test_large_maxima_are_normalized_before_linspace_without_allocation(monkeypatch, strategy, dtype, array):
    maximum = np.iinfo(dtype).max
    wrapped = np.array(maximum, dtype=dtype) if array else dtype(maximum)

    class EdgesObserved(Exception):
        pass

    def observe(start, stop, num):
        assert start == 0.0 and stop == 1.0
        assert type(num) is int
        assert num == int(maximum) + 1
        raise EdgesObserved

    monkeypatch.setattr(metrics.np, "linspace", observe)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(EdgesObserved):
            metrics.calibration_table(Y, P, n_bins=wrapped, strategy=strategy)


def test_brier_reconstruction_uses_normalized_edge_count(monkeypatch):
    original = np.linspace
    observed = []

    def record(start, stop, num):
        assert type(num) is int
        observed.append(num)
        return original(start, stop, num)

    monkeypatch.setattr(metrics.np, "linspace", record)
    actual = metrics.brier_decomposition(Y, P, n_bins=np.uint8(255))
    assert observed == [256, 256]
    assert abs(actual["check"]) < 1e-15


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("count", [1.0, np.float32(2.0), np.array(3.0)])
def test_positive_floating_counts_still_raise_type_error(mode, count):
    with pytest.raises(TypeError):
        evaluate(mode, count)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("count", [0, -1, np.int8(-1), np.array(0, dtype=np.uint8)])
def test_nonpositive_counts_still_raise_value_error(mode, count):
    with pytest.raises(ValueError, match="n_bins must be >= 1"):
        evaluate(mode, count)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("y,p", [([2], [0.5]), ([0, 1], [0.5]), ([0], [np.nan]), ([], [])])
def test_data_validation_still_precedes_bin_controls(mode, y, p):
    class ForbiddenCount:
        def __lt__(self, other):
            raise AssertionError("bin validation preceded data validation")
        def __index__(self):
            raise AssertionError("bin conversion preceded data validation")

    with pytest.raises(ValueError):
        evaluate(mode, ForbiddenCount(), y=y, p=p)


@pytest.mark.parametrize("count", [2, 2.0, np.int8(127)])
def test_unknown_strategy_keeps_its_validation_error(count):
    with pytest.raises(ValueError, match="unknown strategy"):
        metrics.calibration_table(Y, P, n_bins=count, strategy="unknown")
