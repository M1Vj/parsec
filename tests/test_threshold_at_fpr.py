"""Representable predict-none thresholds, runnable with unittest or pytest."""

import unittest

import numpy as np

from parsec.metrics import selective_risk_coverage, threshold_at_fpr


class ThresholdAtFprBoundaryTests(unittest.TestCase):
    def test_excludes_large_tied_maxima(self):
        y = np.array([0, 1])
        for maximum in (1e8, 1e16, -1e16):
            with self.subTest(maximum=maximum):
                scores = np.array([maximum, maximum])
                tau = threshold_at_fpr(y, scores, target_fpr=0.0)
                self.assertGreater(tau, maximum)
                self.assertFalse((scores >= tau).any())

    def test_largest_finite_score_uses_infinite_predict_none_threshold(self):
        scores = np.full(2, np.finfo(float).max)
        tau = threshold_at_fpr([0, 1], scores, target_fpr=0.0)
        self.assertEqual(tau, float("inf"))
        self.assertFalse((scores >= tau).any())

    def test_predict_none_survives_low_precision_comparisons(self):
        for dtype in (np.float16, np.float32):
            for maximum in (0.0, 1e-6, -1e-6, 1.0, -1.0,
                            -float(np.finfo(dtype).smallest_subnormal),
                            np.finfo(dtype).max):
                with self.subTest(dtype=dtype, maximum=maximum):
                    scores = np.full(2, maximum, dtype=dtype)
                    with np.errstate(all="raise"):
                        tau = threshold_at_fpr([0, 1], scores, target_fpr=0.0)
                    self.assertIs(type(tau), float)
                    self.assertGreater(tau, float(scores[0]))
                    self.assertFalse((scores >= tau).any())

    def test_predict_none_preserves_probability_endpoints(self):
        y = np.array([0, 1])
        for maximum in (0.0, 1.0):
            with self.subTest(maximum=maximum):
                scores = np.array([maximum, maximum])
                tau = threshold_at_fpr(y, scores, target_fpr=0.01)
                self.assertGreater(tau, maximum)
                self.assertTrue(np.isfinite(tau))
                self.assertFalse((scores >= tau).any())
                result = selective_risk_coverage(y, scores, target_fpr=0.01)
                self.assertEqual(result["fpr"], 0.0)
                self.assertEqual(result["tpr"], 0.0)

    def test_keeps_attainable_large_score_thresholds(self):
        scores = np.array([1e16, 2e16])
        self.assertEqual(threshold_at_fpr([0, 1], scores, 0.0), 2e16)
        self.assertEqual(threshold_at_fpr([0, 1], scores, 1.0), 1e16)


if __name__ == "__main__":
    unittest.main()
