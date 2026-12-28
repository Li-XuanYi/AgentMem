"""Validate compressed-state minimax against literal membership worlds."""
from functools import lru_cache
from itertools import combinations, permutations
import unittest

from experiments.delivery_credit.optimal import exact, grid


def literal(n, k, b, cap):
    # Choose the hard subfamily requiring the entire common core. Outside
    # this subfamily the same trees still work if they ask only core-containing sets.
    core = frozenset(range(k-b))
    worlds = [core.union(s) for j in range(n-k+b+1)
              for s in combinations(range(k-b, n), j)] + [frozenset({n})]
    tests, decisions = set(), set()
    for j in range(b+1):
        for move in permutations(range(n), j):
            order = move + tuple(i for i in range(n) if i not in move)
            for r in range(1, cap+1):
                delivered = frozenset(order[:r])
                yes = sum(1 << i for i, w in enumerate(worlds) if w <= delivered)
                tests.add(yes)
                if r == k:
                    decisions.add(yes)
    tags = [tuple((d >> i) & 1 for d in decisions) for i in range(len(worlds))]

    @lru_cache(None)
    def can(mask, level):
        labels = {tag for i, tag in enumerate(tags) if mask >> i & 1}
        if len(labels) <= 1:
            return True
        if len(labels) > (1 << level):
            return False
        splits = {mask & q for q in tests} - {0, mask}
        return any(can(part, level-1) and can(mask ^ part, level-1)
                   for part in sorted(splits, key=lambda p:abs(p.bit_count()*2-mask.bit_count())))

    for d in range(1, len(decisions)+1):
        if can((1 << len(worlds))-1, d):
            return d
    raise AssertionError("testing each decision is always sufficient")


class OptimalTests(unittest.TestCase):
    def test_literal(self):
        for n, k, b in [(5, 3, 2), (6, 3, 2), (7, 3, 2), (6, 3, 1)]:
            for cap in range(k, n+1):
                self.assertEqual(exact(n,k,b,cap)["value"], literal(n,k,b,cap))

    def test_gaps_and_core_invariance(self):
        for cap in (6, 7):
            self.assertEqual(exact(7, 3, 2, cap)["value"], 6)
            self.assertEqual(exact(8, 4, 2, cap+1)["value"], 6)
        result = grid(8)
        for row in result["gaps"]:
            self.assertLessEqual(row["lower"], row["value"])
            self.assertLessEqual(row["value"], row["upper"])
