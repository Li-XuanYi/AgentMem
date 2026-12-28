"""Synthetic checks of the J1 objectives, independent of any retrieval data."""
import json
import unittest
from itertools import combinations

try:
    import numpy as np
    import scipy
except ImportError as exc:
    raise unittest.SkipTest("J1 training requires NumPy and SciPy") from exc

from experiments.exchange.objective import _value_grad, fit, prob


LOSSES = ("log", "direct", "conditional")


def reference(w, x, base, context, y, weights, loss, reg):
    """Small-data oracle using explicit candidate pairs and scalar row losses."""
    scores = base + x @ w[:x.shape[2]]
    if loss != "conditional":
        scores = np.column_stack((scores, context @ w[x.shape[2]:]))
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    values = []
    for row, label in zip(p, y):
        if loss == "direct":
            values.append(sum(
                ((row[i] - row[j]) - (int(label == i) - int(label == j))) ** 2
                for i, j in combinations(range(8), 2)
            ) / 7)
        else:
            values.append(-np.log(row[label]))
    return np.average(values, weights=weights) + 0.5 * reg * (w @ w)


class ExchangeObjectiveTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(39)
        self.x = rng.normal(size=(12, 8, 3))
        self.base = rng.normal(size=(12, 8))
        self.context = np.column_stack((np.ones(12), rng.normal(size=12)))
        self.y = np.array([*range(9), 8, 2, 3])
        self.weights = np.arange(1, 13, dtype=float)

    def test_values_and_gradients_against_explicit_oracle(self):
        w = np.array([0.2, -0.4, 0.7, 0.9, -0.1])
        h = 1e-6
        for loss in LOSSES:
            with self.subTest(loss=loss):
                keep = self.y < (8 if loss == "conditional" else 9)
                weights = self.weights[keep]
                args = (self.x[keep], self.base[keep], self.context[keep], self.y[keep],
                        weights / weights.sum(), loss, 0.04)
                value, grad = _value_grad(w, *args)
                self.assertAlmostEqual(value, reference(w, *args), places=12)
                numeric = [(reference(w + step, *args) - reference(w - step, *args)) / (2 * h)
                           for step in h * np.eye(w.size)]
                np.testing.assert_allclose(grad, numeric, atol=1e-8, rtol=1e-6)

    def test_candidate_permutation_preserves_fit(self):
        order = np.array([5, 2, 4, 0, 3, 1, 7, 6])
        relabeled = np.argsort(np.r_[order, 8])[self.y]
        for loss in LOSSES:
            with self.subTest(loss=loss):
                w, stats = fit(self.x, self.base, self.context, self.y, loss=loss)
                x, base = self.x[:, order], self.base[:, order]
                w2, stats2 = fit(x, base, self.context, relabeled, loss=loss)
                self.assertAlmostEqual(stats["fun"], stats2["fun"], places=10)
                np.testing.assert_allclose(w2, w, atol=1e-7)
                p = prob(w, self.x, self.base, self.context, loss=loss)
                np.testing.assert_allclose(prob(w, x, base, self.context, loss=loss), p[:, order])

    def test_weighted_fit_and_conditional_filtering(self):
        self.weights[0] = 0
        for loss in LOSSES:
            with self.subTest(loss=loss):
                w, stats = fit(self.x, self.base, self.context, self.y,
                               loss=loss, weights=self.weights)
                self.assertTrue(stats["success"], stats)
                json.dumps(stats, allow_nan=False)
                keep = (self.weights > 0) & (self.y < (8 if loss == "conditional" else 9))
                self.assertEqual(stats["n"], int(keep.sum()))
                args = (self.x[keep], self.base[keep], self.context[keep], self.y[keep],
                        self.weights[keep], loss, 0.01)
                self.assertAlmostEqual(stats["fun"], reference(w, *args), places=10)
                self.assertLess(stats["fun"], reference(np.zeros(5), *args))
                p = prob(w, self.x, self.base, self.context, loss=loss)
                self.assertEqual(p.shape, (12, 8))
                if loss == "conditional":
                    np.testing.assert_array_equal(w[3:], 0)
                    np.testing.assert_allclose(p.sum(axis=1), 1)
                else:
                    self.assertTrue((p.sum(axis=1) < 1).all())

    def test_nonnegative_bounds_and_large_offsets(self):
        x = np.zeros((2, 8, 1))
        x[:, 0, 0] = -1
        context = np.ones((2, 1))
        base = np.zeros((2, 8))
        w, stats = fit(x, base, context, [0, 0], nonnegative=True)
        self.assertTrue(stats["success"])
        np.testing.assert_array_equal(w, [0, 0])
        base[:, 0] = 2000
        base[:, 1] = -2000
        w, stats = fit(x, base, context, [1, 1])
        self.assertTrue(stats["success"])
        self.assertTrue(np.isfinite(stats["fun"]))
        np.testing.assert_array_equal(prob(w, x, base, context)[:, 0], 1)

    def test_weight_scale_does_not_change_regularization(self):
        args = (self.x, self.base, self.context, self.y)
        w, stats = fit(*args, weights=self.weights)
        w2, stats2 = fit(*args, weights=self.weights * 1e307)
        np.testing.assert_allclose(w, w2, atol=1e-8)
        self.assertAlmostEqual(stats["fun"], stats2["fun"], places=10)

    def test_invalid_training_inputs(self):
        args = (self.x, self.base, self.context)
        with self.assertRaises(ValueError):
            fit(*args, np.full(12, 8), loss="conditional")
        with self.assertRaises(ValueError):
            fit(*args, np.full(12, 9))
        for weights in (np.zeros(12), -self.weights, np.ones(11)):
            with self.assertRaises(ValueError):
                fit(*args, self.y, weights=weights)
