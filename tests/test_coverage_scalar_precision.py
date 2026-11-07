"""Coverage fractions must not narrow the sample-count arithmetic."""

import numpy as np
import pytest

from parsec.metrics import coverage_accuracy_curve, selective_risk_coverage


@pytest.mark.parametrize("dtype", [float, np.float16, np.float32, np.float64])
@pytest.mark.parametrize("n", [7, 999, 2049, 10000, 65536, 100000])
@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.6, 1.0])
def test_coverage_scalar_matches_python_float(dtype, n, fraction):
    # Both classes and tied confidence make index tie-breaking observable.
    y = np.arange(n) % 2
    p = np.full(n, 0.5)
    coverage = dtype(fraction)
    with np.errstate(over="raise", invalid="raise"):
        actual = selective_risk_coverage(y, p, coverage=coverage)
    expected = selective_risk_coverage(y, p, coverage=float(coverage))
    for key in expected:
        if isinstance(expected[key], float) and np.isnan(expected[key]):
            assert np.isnan(actual[key])
        else:
            assert actual[key] == expected[key]
    assert actual["n_retained"] == max(1, round(float(coverage) * n))
    assert actual["n_retained"] <= n


def test_curve_accepts_low_precision_coverage_sequence():
    y = np.arange(100000) % 2
    p = np.full(y.size, 0.5)
    fractions = np.array([0.1, 0.5, 1.0], dtype=np.float16)
    actual = coverage_accuracy_curve(y, p, coverages=fractions)
    expected = coverage_accuracy_curve(y, p, coverages=[float(x) for x in fractions])
    assert actual == expected


@pytest.mark.parametrize("coverage", [0, -0.1, 1.1, np.nan, np.inf, -np.inf])
def test_invalid_coverage_remains_rejected(coverage):
    with pytest.raises(ValueError, match=r"coverage must be in \(0, 1\]"):
        selective_risk_coverage([0, 1], [0.2, 0.8], coverage=coverage)


def test_native_rounding_and_minimum_retention_are_preserved():
    y = [0, 1, 0, 1, 0]
    p = [0.5] * 5
    assert selective_risk_coverage(y, p, coverage=0.5)["n_retained"] == 2
    assert selective_risk_coverage(y, p, coverage=0.0001)["n_retained"] == 1
    assert selective_risk_coverage(y, p, coverage=True)["n_retained"] == 5
    assert selective_risk_coverage(y, p)["n_retained"] == 5


def test_invalid_data_still_precedes_coverage_validation():
    with pytest.raises(ValueError, match="binary"):
        selective_risk_coverage([0, 2], [0.2, 0.8], coverage=0)
    with pytest.raises(ValueError, match="finite"):
        selective_risk_coverage([0, 1], [0.2, np.nan], coverage=0)
    with pytest.raises(TypeError):
        selective_risk_coverage([0, 1], [0.2, 0.8], coverage="0.5")


@pytest.mark.parametrize("coverage", [np.array([0.5]), np.array([[0.5]])])
def test_array_coverage_is_not_newly_accepted(coverage):
    with pytest.raises(TypeError):
        selective_risk_coverage([0, 1], [0.2, 0.8], coverage=coverage)


def test_high_precision_numeric_behavior_is_preserved():
    from decimal import Decimal
    from fractions import Fraction

    y = np.arange(5) % 2
    p = np.full(5, 0.5)
    for coverage in (Decimal("0.50000000000000000001"),
                     Fraction(50000000000000000001, 100000000000000000000)):
        actual = selective_risk_coverage(y, p, coverage=coverage)
        assert actual["n_retained"] == round(coverage * 5) == 3


@pytest.mark.parametrize("coverage", [np.longdouble("0.500000000000000001"), np.array(0.5)])
def test_other_scalar_precision_is_unchanged(coverage):
    actual = selective_risk_coverage(np.arange(5) % 2, np.full(5, 0.5), coverage=coverage)
    assert actual["n_retained"] == round(coverage * 5)
