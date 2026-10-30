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


@pytest.mark.parametrize('max_iter', [0, 1, 3, 200])
def test_large_negative_integer_tolerance_preserves_numpy_behavior(monkeypatch, max_iter):
    # This characterizes finite edge behavior, not a new tolerance policy.
    # The initial interval width is a Python float; after one iteration it
    # becomes np.float64. NumPy versions differ when comparing that scalar
    # with a Python integer outside float64's range. Probe only the primitive,
    # never catch an unexpected error from the function under test.
    calls = []
    original_nll = calibration.nll_loss
    def objective(*args):
        calls.append(args)
        return original_nll(*args)
    monkeypatch.setattr(calibration, 'nll_loss', objective)
    tol = -(10**400)
    numpy_comparison_overflows = False
    try:
        assert np.float64(1.0) > tol
    except OverflowError:
        numpy_comparison_overflows = True

    if max_iter > 0 and numpy_comparison_overflows:
        with pytest.raises(OverflowError):
            calibration.fit_temperature([.25, -.5], [1, 0], tol=tol,
                                        max_iter=max_iter)
        # Preserve the legacy failure point, after one search iteration,
        # rather than allowing an eager float coercion to reject this input.
        assert len(calls) == 4
    else:
        expected = calibration.fit_temperature([.25, -.5], [1, 0], tol=-1,
                                               max_iter=max_iter)
        calls.clear()
        actual = calibration.fit_temperature([.25, -.5], [1, 0], tol=tol,
                                             max_iter=max_iter)
        assert actual == expected
        assert actual['converged'] is False
        assert actual['n_eval'] == max_iter + 2
        assert len(calls) == max_iter + 4
