"""Ranking metrics reject nonfinite scores before interpreting a ranking."""

import math

import numpy as np
import pytest

from parsec import metrics


METRICS = [metrics.average_precision, metrics.auroc]


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_nonfinite_scores_are_rejected_at_every_position(metric, invalid, position, dtype):
    scores = np.array([-2.0, -0.5, 0.5, 3.0], dtype=dtype)
    scores[position] = invalid
    original = scores.copy()
    with pytest.raises(ValueError, match="^scores must be finite$"):
        metric([0, 1, 0, 1], scores)
    np.testing.assert_array_equal(scores, original)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("labels", [[0], [1], [0, 0], [1, 1], [0, 1], [1, 0]])
def test_degenerate_labels_do_not_bypass_score_validation(metric, invalid, labels):
    with pytest.raises(ValueError, match="^scores must be finite$"):
        metric(labels, [invalid] * len(labels))


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("invalid", ["nan", "inf", "-inf", None])
def test_values_converted_to_nonfinite_float_are_rejected(metric, invalid):
    with pytest.raises(ValueError, match="^scores must be finite$"):
        metric([0, 1], [0.5, invalid])


@pytest.mark.parametrize("metric", METRICS)
def test_invalid_scores_are_rejected_before_sorting(metric, monkeypatch):
    def unexpected_sort(*args, **kwargs):
        raise AssertionError("invalid scores must not be ranked")

    monkeypatch.setattr(np, "argsort", unexpected_sort)
    with pytest.raises(ValueError, match="^scores must be finite$"):
        metric([0, 1], [0.5, np.nan])


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("labels,scores", [
    ([0, 1], [np.nan]),
    ([0, 1], [[0.5, np.nan]]),
    ([0, 1], np.nan),
])
def test_shape_validation_still_precedes_finiteness(metric, labels, scores):
    with pytest.raises(ValueError, match="^scores must be 1-D with the same length as y_true$"):
        metric(labels, scores)


@pytest.mark.parametrize("metric", METRICS)
def test_finite_empty_and_single_class_results_are_unchanged(metric):
    assert math.isnan(metric([], []))
    assert math.isnan(metric([0, 0], [-3.0, 4.0]))
    if metric is metrics.average_precision:
        assert metric([1, 1], [-3.0, 4.0]) == 1.0
    else:
        assert math.isnan(metric([1, 1], [-3.0, 4.0]))


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("scores", [
    [-3.0, -1.0, 2.0, 4.0],
    np.array([-3, -1, 2, 4], dtype=np.int64),
    [-np.finfo(float).max, -np.finfo(float).tiny, np.finfo(float).tiny, np.finfo(float).max],
    ["-3.0", "-1.0", "2.0", "4.0"],
])
def test_finite_nonprobability_scores_remain_supported(metric, scores):
    with np.errstate(over="raise", invalid="raise"):
        assert metric([0, 0, 1, 1], scores) == 1.0


@pytest.mark.parametrize("metric", METRICS)
def test_readonly_noncontiguous_inputs_remain_supported_and_unmodified(metric):
    labels = np.array([0, 8, 0, 8, 1, 8, 1, 8])
    scores = np.array([-3.0, np.nan, -1.0, np.inf, 2.0, -np.inf, 4.0, np.nan])
    before_y, before_s = labels.copy(), scores.copy()
    labels.flags.writeable = False
    scores.flags.writeable = False
    assert metric(labels[::2], scores[::2]) == 1.0
    np.testing.assert_array_equal(labels, before_y)
    np.testing.assert_array_equal(scores, before_s)


@pytest.mark.parametrize("metric", METRICS)
def test_finite_ties_and_signed_zero_remain_supported(metric):
    assert metric([1, 0, 1, 0], [-0.0, 0.0, -0.0, 0.0]) == 0.5
