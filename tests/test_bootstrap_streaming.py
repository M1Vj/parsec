"""Bounded-memory resampling preserves integer-seeded scalar statistics."""
import numpy as np
import pytest

from parsec.bootstrap import bootstrap_ci


def matrix_reference(stat_fn, data, n_resamples, alpha, seed):
    arrays = tuple(np.asarray(value) for value in data)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arrays[0]), size=(n_resamples, len(arrays[0])))
    replicates = np.array([stat_fn(*[value[ix] for value in arrays]) for ix in indices], dtype=float)
    usable = replicates[~np.isnan(replicates)]
    if len(usable) == 0:
        raise ValueError("statistic returned NaN on every replicate")
    if len(usable) < 0.9 * n_resamples:
        raise ValueError(f"statistic returned NaN on {n_resamples - len(usable)}/{n_resamples} replicates")
    lo, hi = np.percentile(usable, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(lo=float(lo), hi=float(hi), point=float(stat_fn(*arrays)), n_resamples=n_resamples, n_usable=len(usable), alpha=alpha, seed=seed)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 17])
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_exact_matrix_equivalence_and_joint_sampling(n, seed):
    x = np.arange(n, dtype=float)
    y = 3 * x + 2
    seen = []
    def statistic(a, b):
        np.testing.assert_array_equal(b, 3 * a + 2)
        seen.append(a.copy())
        return float(np.mean(a * a + b))
    actual = bootstrap_ci(statistic, (x, y), n_resamples=101, alpha=0.1, seed=seed)
    expected_rows = np.random.default_rng(seed).integers(0, n, size=(101, n))
    for got, indices in zip(seen[:-1], expected_rows):
        np.testing.assert_array_equal(got, x[indices])
    np.testing.assert_array_equal(seen[-1], x)
    expected = matrix_reference(lambda a, b: float(np.mean(a * a + b)), (x, y), 101, 0.1, seed)
    assert actual == expected


def test_rng_never_allocates_a_replicate_matrix(monkeypatch):
    original = np.random.default_rng
    sizes = []
    class RowOnlyGenerator:
        def __init__(self, seed):
            self.rng = original(seed)
        def integers(self, low, high, size):
            sizes.append(size)
            assert size == 19, "bootstrap must draw only one index row at a time"
            return self.rng.integers(low, high, size=size)
    monkeypatch.setattr(np.random, "default_rng", RowOnlyGenerator)
    result = bootstrap_ci(np.mean, (np.arange(19),), n_resamples=103, seed=9)
    assert sizes == [19] * 103
    assert result["n_usable"] == 103


@pytest.mark.parametrize("nan_count", [0, 10, 11, 100])
def test_nan_policy_and_scalar_call_order_unchanged(nan_count):
    def factory():
        calls = 0
        def statistic(a):
            nonlocal calls
            calls += 1
            return np.nan if calls <= nan_count else float(a.mean())
        return statistic
    x = np.arange(7)
    if nan_count > 10:
        with pytest.raises(ValueError) as old:
            matrix_reference(factory(), (x,), 100, 0.05, 3)
        with pytest.raises(ValueError) as new:
            bootstrap_ci(factory(), (x,), n_resamples=100, seed=3)
        assert str(new.value) == str(old.value)
    else:
        assert bootstrap_ci(factory(), (x,), n_resamples=100, seed=3) == matrix_reference(factory(), (x,), 100, 0.05, 3)


@pytest.mark.parametrize("kwargs", [{"n_resamples": 99}, {"alpha": 0}, {"alpha": 1}, {"alpha": np.nan}])
def test_invalid_controls_do_not_call_statistic(kwargs):
    def forbidden(*args):
        raise AssertionError("statistic must not be evaluated")
    with pytest.raises(ValueError):
        bootstrap_ci(forbidden, (np.arange(3),), **kwargs)


def test_callback_exception_propagates_without_further_calls():
    calls = []
    failure = RuntimeError("synthetic callback failure")
    def statistic(a):
        calls.append(1)
        raise failure
    with pytest.raises(RuntimeError) as caught:
        bootstrap_ci(statistic, (np.arange(3),), n_resamples=100)
    assert caught.value is failure
    assert len(calls) == 1


@pytest.mark.parametrize("data", [(np.array([]),), (np.arange(3), np.arange(2))])
def test_invalid_data_is_rejected_before_statistic(data):
    def forbidden(*args):
        raise AssertionError("statistic must not be evaluated")
    with pytest.raises(ValueError):
        bootstrap_ci(forbidden, data, n_resamples=100)
