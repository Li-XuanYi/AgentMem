"""Synthetic checks using physical permutations and one-bit prefix answers."""

import unittest
from functools import lru_cache
from itertools import combinations, permutations
from math import comb

from experiments.delivery_credit.depth import bounds, recover, succeeds


def order(n, move):
    return move + tuple(i for i in range(n) if i not in move)


def simulate(n, k, b, cap, gold):
    calls = []

    def probe(move, length):
        assert 0 <= length <= cap
        assert len(set(move)) == len(move) <= b
        assert all(0 <= i < n for i in move)
        calls.append((move, length))
        return gold.issubset(order(n, move)[:length])

    return recover(n, k, b, cap, probe), calls


class DeliveryDepthTest(unittest.TestCase):
    def test_all_small_tables(self):
        for n in range(3, 8):
            pool = range(n)
            golds = [
                set(items)
                for size in range(1, n + 1)
                for items in combinations(pool, size)
            ] + [{-1}, {-1, 0}]
            for k in range(2, n):
                for b in range(1, k):
                    moves = [
                        move
                        for size in range(b + 1)
                        for move in permutations(pool, size)
                    ]
                    prefixes = [set(order(n, move)[:k]) for move in moves]
                    marks, tables = {}, {}
                    worst = {cap: 0 for cap in range(k, n + 1)}
                    for gold in golds:
                        table = tuple(gold <= prefix for prefix in prefixes)
                        expected = tuple(sorted(gold - set(range(k - b)))) if any(table) else None
                        self.assertEqual(marks.setdefault(table, expected), expected)
                        if expected not in tables:
                            tables[expected] = tuple(
                                succeeds(n, k, b, expected, move) for move in moves
                            )
                        self.assertEqual(table, tables[expected])
                        for cap in worst:
                            mark, calls = simulate(n, k, b, cap, gold)
                            self.assertEqual(mark, expected, (n, k, b, cap, gold))
                            worst[cap] = max(worst[cap], len(calls))
                    q = n - k + b
                    self.assertEqual(len(marks), 1 + sum(comb(q, j) for j in range(b + 1)))
                    previous = comb(q, b)
                    for cap, count in worst.items():
                        result = bounds(n, k, b, cap)
                        self.assertLessEqual(result.lower, count)
                        self.assertLessEqual(count, result.upper)
                        self.assertLessEqual(result.upper, previous)
                        previous = result.upper

    def test_middle_and_core_are_not_lost(self):
        # The first successful deep pair (7,9) contains a filler. Position 6
        # must be recovered from the middle interval, despite the hit at K=9.
        for gold, expected in [
            ({2}, ()),
            ({2, 9}, (9,)),
            ({2, 6, 9}, (6, 9)),
            ({2, 6, 7, 9}, None),
            ({2, 6, 9, -1}, None),
        ]:
            mark, calls = simulate(10, 5, 2, 9, gold)
            self.assertEqual(mark, expected)
            for move, length in calls:
                self.assertTrue({0, 1, 2}.issubset(order(10, move)[:length]))

    def test_exact_fifty_item_curve(self):
        for cap in range(5, 51):
            result = bounds(50, 5, 2, cap)
            target = max(comb(52 - cap, 2), 12)
            self.assertEqual((result.information, result.isolated), (11, 12))
            self.assertEqual((result.lower, result.upper), (target, target))
            mark, calls = simulate(50, 5, 2, cap, {-1})
            self.assertIsNone(mark)
            if cap <= 46:
                self.assertEqual(len(calls), target)

    def test_single_move_blocks(self):
        for cap in range(5, 51):
            result = bounds(50, 5, 1, cap)
            target = max(51 - cap, 7)
            self.assertEqual((result.lower, result.upper), (target, target))
            for item in range(4, 50):
                mark, calls = simulate(50, 5, 1, cap, {3, item})
                self.assertEqual(mark, (item,))
                self.assertLessEqual(len(calls), target)
                if item > 4:
                    mark, calls = simulate(50, 5, 1, cap, {3, 4, item})
                    self.assertIsNone(mark)
                    self.assertLessEqual(len(calls), target)

    def test_deep_caps_at_fifty_items(self):
        # All reachable marks plus the overflowing twins in the lower bound.
        @lru_cache(maxsize=None)
        def prefix(move, length):
            return set(order(50, move)[:length])

        for cap in range(47, 51):
            worst = 0
            for size in range(3):
                for items in combinations(range(3, 50), size):
                    for extra in [False, True] if size == 2 and 3 not in items else [False]:
                        gold = {0, 1, 2, *items}
                        if extra:
                            gold.add(3)
                        count = 0

                        def probe(move, length):
                            nonlocal count
                            self.assertLessEqual(length, cap)
                            self.assertLessEqual(len(move), 2)
                            count += 1
                            return gold <= prefix(move, length)

                        mark = recover(50, 5, 2, cap, probe)
                        self.assertEqual(mark, None if extra else items)
                        worst = max(worst, count)
            self.assertEqual(worst, 12)

    def test_invalid_inputs(self):
        for args in [(5, 3, 0, 3), (5, 3, 3, 4), (5, 5, 2, 5), (5, 3, 2, 2), (5, 3, 2, 6)]:
            with self.assertRaises(ValueError):
                bounds(*args)
        for move in [(1, 1), (0, 1, 2), (-1,), (5,)]:
            with self.assertRaises(ValueError):
                succeeds(5, 3, 2, (), move)


if __name__ == "__main__":
    unittest.main()
