"""Coverage must never interpret invalid class IDs as NumPy indices."""
import numpy as np
import pytest

from parsec.conformal import marginal_coverage


@pytest.mark.parametrize('labels', [
    [-1, -1], [-2, 0], [-3, 0], [0, 2],
    np.array([0, 2**64 - 1], dtype=np.uint64),
    [0.0, 1.0], [True, False], ['0', '1'],
    np.array([0, 1], dtype=object),
])
def test_invalid_labels_raise_value_error(labels):
    with pytest.raises(ValueError, match='integer class indices'):
        marginal_coverage([[False, True], [False, True]], labels)


@pytest.mark.parametrize('dtype', [np.int8, np.int64, np.uint8, np.uint64])
def test_valid_labels_match_scalar_oracle(dtype):
    rng = np.random.default_rng(47)
    for classes in [1, 2, 7]:
        sets = rng.integers(0, 2, size=(50, classes)).astype(bool)
        labels = rng.integers(0, classes, size=50).astype(dtype)
        expected = sum(bool(sets[i, int(label)]) for i, label in enumerate(labels)) / 50
        assert marginal_coverage(sets, labels) == expected


def test_empty_integer_labels_preserve_nan_behavior():
    with pytest.warns(RuntimeWarning):
        assert np.isnan(marginal_coverage(np.zeros((0, 2)), np.array([], dtype=int)))


def test_nonempty_zero_class_sets_reject_labels():
    with pytest.raises(ValueError, match='integer class indices'):
        marginal_coverage(np.zeros((1, 0)), [0])


@pytest.mark.parametrize('sets, labels', [([[True]], [0, 0]), ([True], [0]), ([[True]], [[0]])])
def test_shape_validation_is_preserved(sets, labels):
    with pytest.raises(ValueError, match='shapes'):
        marginal_coverage(sets, labels)
