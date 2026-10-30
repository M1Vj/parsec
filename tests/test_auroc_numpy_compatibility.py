"""AUROC supports both NumPy 1.24's trapz and modern trapezoid APIs."""
import numpy as np
import pytest

from parsec.metrics import auroc


def _area(y, x):
    return np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("labels,scores,expected", [
    ([0, 1], [0., 1.], 1.),
    ([0, 1], [1., 0.], 0.),
    ([0, 1], [1., 1.], .5),
    ([0, 1, 0, 1], [2., 2., 1., 0.], .375),
])
def test_supported_integrator_names(monkeypatch, modern, labels, scores, expected):
    calls = []
    def integrate(y, x):
        calls.append((y.copy(), x.copy()))
        return _area(y, x)
    monkeypatch.delattr(np, "trapezoid", raising=False)
    monkeypatch.delattr(np, "trapz", raising=False)
    monkeypatch.setattr(np, "trapezoid" if modern else "trapz", integrate, raising=False)
    assert auroc(labels, scores) == pytest.approx(expected)
    assert len(calls) == 1


def test_modern_api_preferred_when_both_exist(monkeypatch):
    def obsolete(*args, **kwargs):
        raise AssertionError("legacy API must not be used on modern NumPy")
    monkeypatch.setattr(np, "trapezoid", _area, raising=False)
    monkeypatch.setattr(np, "trapz", obsolete, raising=False)
    assert auroc([0, 1], [0., 1.]) == 1.


def test_real_installed_numpy_api():
    assert auroc([0, 1], [0., 1.]) == 1.
