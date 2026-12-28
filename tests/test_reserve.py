import unittest

from experiments.reserve.check import finite, separation, sharp_examples
from experiments.reserve.slots import cut, depths, layout, reference, TIERS
from experiments.reserve.union import check, possible, union, worst


class CertificateTests(unittest.TestCase):
    def test_arbitrary_summary(self):
        self.assertEqual(check(), {"summaries": 7270, "bounds": 48})
        self.assertEqual(worst((1, 1), (((2, 1), 0),), (1, 2)), 2)
        self.assertEqual(worst((2, 1), (((2, 1), 2),), (1, 2)), 6)
        self.assertFalse(possible([0, 0], 1, (2, 0), 3))
        self.assertFalse(possible([3, 0], 0, (2, 0), 1))
        self.assertTrue(possible([3, 0], 0, (2, 0), 2))

    def test_positive_quota_assumption(self):
        self.assertEqual(union([0], [1], (((1, 0), 1),)), [])
        self.assertEqual(union([0], [1], (((1, 0), 1), ((0, 1), 0))), [0])

    def test_short_orders(self):
        self.assertEqual(finite(2, 4), {"interventions": 2816, "updates": 6144})
        self.assertGreater(sharp_examples(2), 100)

    def test_matching_differs_from_isolated(self):
        self.assertEqual(cut([0, 1, 2], [0, 0, 1], (1, 1), (1, 1)), ([0, 1], [2]))
        self.assertEqual(cut([0, 1, 2], [0, 0, 1], (1, 1), (1, 1), True), ([0, 2], [1]))
        self.assertEqual(reference([0, 1, 2], [0, 0, 1], (1, 1), 0), [1, 2])

    def test_simultaneous_change_costs_two(self):
        self.assertEqual(depths((1, 1), (0, 2), 1)[1], 2)
        items = [1, 1, 1]
        self.assertEqual(cut(range(3), items, (1, 1), (1, 1)), ([0], [1]))
        self.assertEqual(reference(range(3), items, (0, 2), 0), [1, 2])

    def test_empty_tier_and_clipping(self):
        self.assertEqual(depths((3, 2), (3, 0), 3)[1], 0)
        self.assertEqual(depths((0, 0), (9, 1))[1], 1)
        self.assertEqual(depths((2, 2, 2, 2), (1, 3, 1, 3)), (0, 1, 1, 1))
        with self.assertRaises(ValueError):
            depths((1,), (-1,))

    def test_separation(self):
        self.assertEqual(separation(16), dict(budget=32, winners=17,
                                              byte_greedy=136, nested=17))

    def test_quotas(self):
        for space in (7168, 15360, 31744):
            for d in range(3):
                m = layout(space, d)
                self.assertLess(space-sum((n+d)*t for n, t in zip(m, TIERS)), min(TIERS))
                self.assertLessEqual(sum((n+d)*t for n, t in zip(m, TIERS)), space)
        with self.assertRaises(ValueError):
            layout(1)


if __name__ == "__main__":
    unittest.main()
