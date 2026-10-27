"""Bounded search-control validation, independent of binary-NLL arithmetic."""
import numpy as np
import pytest
import parsec.calibration as calibration


@pytest.mark.parametrize('name', ['t_min', 't_max', 'tol'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), np.float64('nan'), np.float64('inf'), np.float64('-inf')])
def test_nonfinite_controls_rejected_before_objective(monkeypatch, name, value):
    calls = []
    def objective(*args):
        calls.append(args)
        return 0.0
    monkeypatch.setattr(calibration, 'nll_loss', objective)
    with pytest.raises(ValueError, match='must be finite'):
        calibration.fit_temperature([.25, -.5], [1, 0], **{name: value})
    assert calls == []


@pytest.mark.parametrize('kwargs', [{}, {'tol': 1e-5}, {'t_max': 2.0}, {'t_min': .1, 't_max': 2.0}, {'t_min': np.float64(.1), 'tol': np.float64(1e-5)}])
def test_finite_controls_still_fit(kwargs):
    result = calibration.fit_temperature([.25, -.5, .75, -1.], [1, 0, 1, 0], **kwargs)
    assert all(np.isfinite(result[key]) for key in ('temperature', 'nll_before', 'nll_after', 'nll_improvement'))
    assert result['nll_improvement'] > 0
    assert result['converged'] is True


@pytest.mark.parametrize('kwargs', [{'tol': 0}, {'tol': -1e-6}, {'max_iter': 0}, {'max_iter': 1}])
def test_finite_edge_policy_remains_unchanged(kwargs):
    # Existing behavior is characterized, not endorsed as a broader contract.
    result = calibration.fit_temperature([.25, -.5], [1, 0], **kwargs)
    assert result['converged'] is False
    assert result['n_eval'] == kwargs.get('max_iter', 200) + 2


@pytest.mark.parametrize('kwargs', [{'t_min': 0}, {'t_min': -1}, {'t_min': 2, 't_max': 1}, {'t_min': 1, 't_max': 1}])
def test_existing_finite_bound_rejections(kwargs):
    with pytest.raises(ValueError, match='need 0 < t_min < t_max'):
        calibration.fit_temperature([.25, -.5], [1, 0], **kwargs)


@pytest.mark.parametrize('tol', [10**400, np.longdouble(np.finfo(np.longdouble).max)])
def test_large_finite_tolerance_is_not_coerced_to_infinity(tol):
    result = calibration.fit_temperature([.25, -.5], [1, 0], tol=tol)
    assert result['temperature'] == 1.0
    assert result['n_eval'] == 2
    assert result['converged'] is True


def test_large_negative_integer_tolerance_preserves_existing_error():
    with pytest.raises(OverflowError):
        calibration.fit_temperature([.25, -.5], [1, 0], tol=-(10**400))
