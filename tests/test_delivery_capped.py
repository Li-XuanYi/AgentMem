"""Synthetic exhaustive checks against full stable moves, without corpus access."""

import unittest
from itertools import permutations
from math import comb

from experiments.delivery_credit.capped import Caps


def orders(c):
    items = tuple(range(1, c.n + 1))
    return {
        a: a + tuple(i for i in items if i not in a)
        for size in range(c.b + 1)
        for a in permutations(items, size)
    }


def first_direct(order, gold, k):
    for j in range(1, k + 1):
        if gold.issubset(order[:j]):
            return j
    return None


class TestCapped(unittest.TestCase):
    def test_exhaustive_tables(self):
        for n in range(3, 7):
            for k in range(2, n):
                for b in range(1, k):
                    c = Caps(n, k, b)
                    actions = orders(c)
                    top_sets = {frozenset(p[:k]) for p in actions.values()}
                    total = comb(n - c.h, b)
                    self.assertEqual(len(top_sets), total)
                    tables = ({}, {})
                    worst = [0, 0]
                    for mask in range(1, (1 << n) + 1):
                        # One representative with an out-of-pool requirement.
                        g = {i + 1 for i in range(n + 1) if mask & (1 << i)}
                        tags = c.tags(g)
                        actual = tuple(first_direct(p, g, k) for p in actions.values())
                        hits = tuple(j is not None for j in actual)
                        self.assertEqual(actual, tuple(c.first(tags[1], a) for a in actions))
                        self.assertEqual(hits, tuple(c.top_hit(tags[0], a) for a in actions))
                        for idx, table in enumerate((hits, actual)):
                            self.assertEqual(tables[idx].setdefault(table, tags[idx]), tags[idx])
                        counts = self._check_recovery(c, g, actions, tags)
                        worst = [max(x, y) for x, y in zip(worst, counts)]
                    self.assertEqual(tuple(map(len, tables)), c.class_counts())
                    self.assertEqual(worst[0], total)
                    lower = total - 1 + (c.h + 1).bit_length()
                    self.assertGreaterEqual(worst[1], lower)
                    if n - k >= c.h.bit_length() + 2:
                        self.assertEqual(worst[1], lower)

    def _check_recovery(self, c, gold, actions, tags):
        counts = []
        for idx, recover in enumerate((c.recover_top, c.recover_rank)):
            calls = []

            def probe(a, j):
                self.assertTrue(1 <= j <= c.k)
                if not idx:
                    self.assertEqual(j, c.k)
                calls.append((a, j))
                return gold.issubset(actions[a][:j])

            self.assertEqual(recover(probe), tags[idx])
            self.assertEqual(len(calls), len(set(calls)))
            counts.append(len(calls))
            long_calls = []

            def long_probe(a, j):
                self.assertTrue(1 <= j <= c.n)
                long_calls.append((a, j))
                self.assertEqual(c.prefix(a, j), actions[a][:j])
                return gold.issubset(actions[a][:j])

            self.assertEqual(c.recover_long(long_probe, rank=bool(idx)), tags[idx])
            bound = c.b * (len(c.tail) + 1).bit_length() + 1
            if idx:
                bound = c.b * (c.n + 1).bit_length() + (c.h + 1).bit_length()
            self.assertLessEqual(len(long_calls), bound)
        self.assertLessEqual(counts[0], comb(len(c.tail), c.b))
        self.assertLessEqual(counts[1], comb(len(c.tail), c.b) + (c.b + 1) * c.h.bit_length())
        return counts

    def test_fifty_items(self):
        c = Caps(50, 5, 2)
        self.assertEqual(c.class_counts(), (1130, 4661))
        actions = orders(c)
        cases = [{51}, {1}, {2, 3}, {1, 10}, {4, 5, 6}]
        cases += [set(range(1, t + 1)) | {49, 50} for t in range(4)]
        queries = [self._check_recovery(c, g, actions, c.tags(g)) for g in cases]
        self.assertEqual([max(q) for q in zip(*queries)], [1081, 1083])

    def test_top_cannot_recover_rank(self):
        c = Caps(4, 3, 1)
        self.assertEqual(c.tags({1})[0], c.tags({2})[0])
        self.assertNotEqual(c.tags({1})[1], c.tags({2})[1])
        self.assertEqual(c.tags({3, 4}), c.tags({5}))

    def test_invalid_input(self):
        for args in ((5, 3, 0), (5, 3, 3), (5, 5, 1)):
            with self.assertRaises(ValueError):
                Caps(*args)
        with self.assertRaises(ValueError):
            Caps(5, 3, 1).tags([])


if __name__ == "__main__":
    unittest.main()
