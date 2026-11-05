"""Class indices must not silently become NumPy boolean index masks."""

import itertools

import numpy as np
import pytest

from parsec.calibration import fit_temperature, nll_loss
from parsec.conformal import nonconformity_scores


LOGITS = np.array([[2.0, -1.0], [-1.0, 2.0]])
PROBS = np.array([[0.9, 0.1], [0.1, 0.9]])


@pytest.mark.parametrize("labels", list(itertools.product([False, True], repeat=2)))
@pytest.mark.parametrize("scorer, values", [(nll_loss, LOGITS), (nonconformity_scores, PROBS)])
def test_boolean_class_indices_are_rejected(scorer, values, labels):
    # Both True values previously selected the two diagonal entries, rather
    # than the requested classes, returning falsely low losses/scores.
    with pytest.raises(ValueError, match="integer class indices"):
        scorer(values, np.array(labels))


@pytest.mark.parametrize("labels", [
    [0.0, 1.0], [0.5, 1.0], [float("nan"), 1.0], [0.0, float("inf")],
    np.array([0, 1], dtype=complex), ["0", "1"],
    np.array([0, 1], dtype=object),
    np.array([0, 1], dtype="timedelta64[D]"),
    np.array([0, 1], dtype="datetime64[D]"),
])
@pytest.mark.parametrize("scorer, values", [(nll_loss, LOGITS), (nonconformity_scores, PROBS)])
def test_noninteger_class_indices_raise_value_error(scorer, values, labels):
    with pytest.raises(ValueError, match="integer class indices"):
        scorer(values, labels)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64,
                                  np.uint8, np.uint16, np.uint32, np.uint64])
def test_integer_dtypes_match_per_row_oracles(dtype):
    logits = np.array([[2.0, -1.0, 0.3], [-1.0, 2.0, 0.4], [0.1, -0.2, 0.0]])
    probs = np.array([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]])
    labels = np.array([2, 0, 1], dtype=dtype)
    expected_nll = np.mean([
        np.log(np.exp(row).sum()) - row[int(label)]
        for row, label in zip(logits, labels)
    ])
    expected_scores = [1.0 - row[int(label)] for row, label in zip(probs, labels)]
    assert nll_loss(logits, labels) == pytest.approx(expected_nll)
    np.testing.assert_array_equal(nonconformity_scores(probs, labels), expected_scores)


@pytest.mark.parametrize("labels", [[-1, 1], [0, 2], np.array([0, 2**64-1], dtype=np.uint64)])
@pytest.mark.parametrize("scorer, values", [(nll_loss, LOGITS), (nonconformity_scores, PROBS)])
def test_integer_bounds_remain_validated(scorer, values, labels):
    with pytest.raises(ValueError):
        scorer(values, labels)


@pytest.mark.parametrize("labels", [[0], [[0, 1]], 0, np.array([], dtype=int)])
@pytest.mark.parametrize("scorer, values", [(nll_loss, LOGITS), (nonconformity_scores, PROBS)])
def test_shape_errors_remain_value_errors(scorer, values, labels):
    with pytest.raises(ValueError):
        scorer(values, labels)


def test_temperature_fit_rejects_boolean_multiclass_indices():
    with pytest.raises(ValueError, match="integer class indices"):
        fit_temperature(LOGITS, [True, True])


@pytest.mark.parametrize("labels", [[False, True], [0.0, 1.0], [0, 1]])
def test_binary_nll_label_compatibility_is_preserved(labels):
    logits = np.array([-2.0, 2.0])
    assert nll_loss(logits, labels) == pytest.approx(np.log1p(np.exp(-2.0)))


def test_plain_integer_lists_keep_class_index_semantics():
    assert nll_loss(LOGITS, [1, 1]) == pytest.approx(1.5 + np.log1p(np.exp(-3.0)))
    np.testing.assert_allclose(nonconformity_scores(PROBS, [1, 1]), [0.9, 0.1])
