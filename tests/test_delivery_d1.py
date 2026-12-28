"""Synthetic checks only. Run with python -m unittest discover -s tests -p test_delivery_d1.py."""

import json
import unittest

try:
    import numpy as np
    import scipy
except ImportError as exc:
    raise unittest.SkipTest("D1 tests require NumPy and SciPy") from exc

from experiments.delivery_credit import d1


def _reference(x, gold, costs, w):
    """Direct per-question definitions, independent of the flattened gradients."""
    f = x @ w
    other = [i for i in range(len(x)) if i not in gold]
    a = costs[other] / costs[other].sum()
    gaps = f[other, None] - f[gold]
    pooled = np.log1p(np.exp(gaps).sum(axis=1))
    return {
        "d1": a @ pooled,
        "d1_pair": a @ np.log1p(np.exp(gaps)).mean(axis=1),
        "d1_uniform": pooled.mean(),
        "d1_hard": a @ np.log1p(np.exp(f[other] - f[gold].min())),
        "d1_lsep": np.log1p(np.exp(gaps).sum()),
        "d1_lr": (np.log1p(np.exp(f[other])).mean() + np.log1p(np.exp(-f[gold])).mean()) / 2,
    }


class TestDeliveryD1(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(320)
        self.xs = [rng.normal(size=(n, 4)) for n in (5, 3, 8)]
        self.gold = [[1, 3], [2], [0, 2, 5]]
        self.costs = [rng.integers(1, 1000, len(x)) for x in self.xs]
        self.w = np.array([0.4, -0.2, 0.1, 0.6])

    def test_losses_and_gradients(self):
        batch = d1._Batch(self.xs, self.gold, self.costs)
        reference = [_reference(x, g, c, self.w)
                     for x, g, c in zip(self.xs, self.gold, self.costs)]
        for name in d1.METHODS:
            with self.subTest(name=name):
                loss, grad = batch.objective(self.w, name)
                expected = np.mean([q[name] for q in reference]) + 0.0005 * (self.w @ self.w)
                self.assertAlmostEqual(loss, expected, places=12)
                numerical = [(batch.objective(self.w + h, name)[0]
                              - batch.objective(self.w - h, name)[0]) / 2e-6
                             for h in np.eye(4) * 1e-6]
                np.testing.assert_allclose(grad, numerical, rtol=1e-6, atol=1e-8)

    def test_single_positive_and_equal_costs(self):
        batch = d1._Batch(self.xs, [[g[0]] for g in self.gold], self.costs)
        equal = d1._Batch(self.xs, self.gold, [np.ones(len(x)) for x in self.xs])
        for data, name in ((batch, "d1_pair"), (batch, "d1_hard"), (equal, "d1_uniform")):
            expected = data.objective(self.w, "d1")
            actual = data.objective(self.w, name)
            self.assertAlmostEqual(actual[0], expected[0])
            np.testing.assert_allclose(actual[1], expected[1])

    def test_hard_ties_and_extreme_gaps(self):
        data = d1._Batch([np.eye(3)], [[0, 2]], [[1, 1, 1]])
        loss, grad = data.objective(np.zeros(3), "d1_hard")
        self.assertAlmostEqual(loss, np.log(2))
        np.testing.assert_allclose(grad, [-0.25, 0.5, -0.25])
        with np.errstate(over="raise", invalid="raise"):
            for name in d1.METHODS:
                loss, grad = data.objective(np.array([-2000., 1000., 3000.]), name)
                self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())

    def test_byte_bound_with_stable_ties(self):
        x, gold, c = np.eye(5), [1, 3], self.costs[0]
        batch = d1._Batch([x], [gold], [c])
        for w in (np.zeros(5), np.arange(5.), np.array([1., 2., -3., 0., -1.])):
            order = np.argsort(-w, kind="stable")
            end = max(list(order).index(j) for j in gold) + 1
            delivered = c[order[:end]].sum() - 1
            excess = delivered - (c[gold].sum() - 1)
            loss = batch.objective(w, "d1")[0] - d1.L2 * (w @ w) / 2
            self.assertLessEqual(excess / c[[0, 2, 4]].sum(), loss / np.log(2))

    def test_fit_and_json_round_trip(self):
        models, stats = d1.fit([[[1.], [-1.]], [[2.]]], [[0], [0]], [[7, 4], [1]])
        models, stats = json.loads(json.dumps([models, stats], allow_nan=False))
        self.assertEqual(stats["train_questions"], 1)
        self.assertEqual(stats["all_positive_skipped"], 1)
        self.assertEqual(stats["prefix_calls"], 0)
        outputs = d1.scores(models, np.array([[-1.], [1.]]))
        self.assertEqual(set(outputs), set(d1.METHODS))
        for name, s in outputs.items():
            self.assertGreater(s[1], s[0])
            self.assertGreater(stats["optimizers"][name]["nfev"], 0)
            self.assertTrue(stats["optimizers"][name]["success"])

    def test_bad_inputs(self):
        for g, c in (([], [1, 2]), ([2], [1, 2]), ([-1], [1, 2]), ([0, 0], [1, 2]),
                     ([1, 0], [1, 2]), ([0, 1], [1, 2]), ([0], [0, 2]), ([1], [1, np.nan])):
            with self.subTest(g=g, c=c), self.assertRaises(ValueError):
                d1.fit([np.eye(2)], [g], [c])


if __name__ == "__main__":
    unittest.main()
