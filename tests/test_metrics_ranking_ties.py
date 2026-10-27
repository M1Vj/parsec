"""Threshold AP and pairwise ROC regressions on finite binary inputs."""
from fractions import Fraction
from itertools import permutations, product
import math

import numpy as np
import pytest

from parsec.metrics import average_precision, auroc


def threshold_ap(labels, scores):
    positives = sum(labels)
    if not positives:
        return math.nan
    result, previous_tp = Fraction(0), 0
    for threshold in sorted(set(scores), reverse=True):
        selected = [y for y, score in zip(labels, scores) if score >= threshold]
        tp = sum(selected)
        result += Fraction(tp - previous_tp, positives) * Fraction(tp, len(selected))
        previous_tp = tp
    return float(result)


def pairwise_auc(labels, scores):
    positives = [s for y, s in zip(labels, scores) if y]
    negatives = [s for y, s in zip(labels, scores) if not y]
    if not positives or not negatives:
        return math.nan
    return float(sum((Fraction(int(p > n)) + Fraction(int(p == n), 2)
                      for p in positives for n in negatives), Fraction(0))
                 / (len(positives) * len(negatives)))


@pytest.mark.parametrize('labels', ([1, 0], [0, 1], [1, 0, 0, 1, 0]))
def test_constant_scores_have_prevalence_ap_and_half_auc(labels):
    scores = [0.5] * len(labels)
    assert average_precision(labels, scores) == pytest.approx(sum(labels) / len(labels))
    assert auroc(labels, scores) == 0.5


def test_highest_mixed_tie_keeps_initial_roc_area():
    assert auroc([1, 0, 0], [0.9, 0.9, 0.1]) == 0.75
    assert average_precision([1, 0, 0], [0.9, 0.9, 0.1]) == 0.5


def test_tied_group_permutations_are_invariant():
    rows = [(1, 0.8), (0, 0.8), (1, 0.2), (0, 0.2)]
    expected_ap = threshold_ap(*zip(*rows))
    expected_auc = pairwise_auc(*zip(*rows))
    for ordering in permutations(rows):
        labels, scores = zip(*ordering)
        assert average_precision(labels, scores) == pytest.approx(expected_ap)
        assert auroc(labels, scores) == pytest.approx(expected_auc)


def test_small_finite_inputs_match_independent_exact_oracles():
    for size in range(1, 5):
        for labels in product((0, 1), repeat=size):
            for scores in product((-1.0, 0.0, 1.0), repeat=size):
                for metric, expected in ((average_precision, threshold_ap(labels, scores)),
                                         (auroc, pairwise_auc(labels, scores))):
                    actual = metric(labels, scores)
                    assert math.isnan(actual) if math.isnan(expected) else actual == pytest.approx(expected)


@pytest.mark.parametrize('labels,scores,ap,auc', [
    ([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 1, 1),
    ([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9], 5/12, 0),
    ([1, 0, 1, 0], [0.9, 0.8, 0.2, 0.1], 5/6, 0.75),
])
def test_untied_controls(labels, scores, ap, auc):
    assert average_precision(labels, scores) == pytest.approx(ap)
    assert auroc(labels, scores) == pytest.approx(auc)


def test_extreme_finite_ties_need_no_score_subtraction():
    largest = np.finfo(float).max
    labels, scores = [1, 0, 1, 0], [largest, largest, -largest, -largest]
    with np.errstate(over='raise', invalid='raise'):
        assert average_precision(labels, scores) == 0.5
        assert auroc(labels, scores) == 0.5


@pytest.mark.parametrize('metric', [average_precision, auroc])
def test_shape_label_and_degenerate_contracts_are_preserved(metric):
    assert math.isnan(metric([], []))
    assert math.isnan(metric([0, 0], [0.5, 0.5]))
    if metric is average_precision:
        assert metric([1, 1], [0.5, 0.5]) == 1
    else:
        assert math.isnan(metric([1, 1], [0.5, 0.5]))
    for labels, scores in [([0, 1], [0.5]), ([0, 1], [[0.5, 0.5]]),
                           ([[0, 1]], [0.5, 0.5]), ([0, 2], [0.5, 0.5])]:
        with pytest.raises(ValueError):
            metric(labels, scores)


def test_metrics_do_not_mutate_inputs():
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.9, 0.1, 0.1])
    before_y, before_s = labels.copy(), scores.copy()
    average_precision(labels, scores)
    auroc(labels, scores)
    np.testing.assert_array_equal(labels, before_y)
    np.testing.assert_array_equal(scores, before_s)
