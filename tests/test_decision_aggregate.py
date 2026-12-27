import unittest

from experiments.decision_memory.aggregate import holm, leaders, permutation


class TestComparison(unittest.TestCase):
    def test_non_monotone_products(self):
        self.assertEqual(holm(dict(a=.01, b=.011, c=.8)), dict(a=.03, b=.03, c=.8))

    def test_cluster_invariance_to_order(self):
        stories = [(2, 3), (1,), (2,), (1, 2), (1, 2, 3)]
        self.assertEqual(leaders(stories), [(2,), (1,), (2,), (1,), (1,)])

    def test_exact_flip(self):
        self.assertEqual(permutation([1, 2, 3, 0]), .25)
        self.assertEqual(permutation([1, 1, -2, 0]), 1.)
        self.assertEqual(permutation([0] * 4), 1.)
