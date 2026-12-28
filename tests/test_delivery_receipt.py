"""Synthetic checks against direct prefix scans and compatible evidence sets."""

import json
import unittest
from collections import defaultdict
from itertools import combinations, permutations
from math import comb

from experiments.delivery_credit import receipt


def _sets(n):
    for size in range(1, n + 1):
        for items in combinations(range(n), size):
            yield frozenset(items)


def _orders(n, b):
    for size in range(b + 1):
        for move in permutations(range(n), size):
            yield move, move + tuple(i for i in range(n) if i not in move)


def _scan(order, gold):
    missing = set(gold)
    for rank, item in enumerate(order, 1):
        missing.discard(item)
        if not missing:
            return rank
    return len(order) + 1


class ReceiptTests(unittest.TestCase):
    def test_all_tables_and_classes(self):
        for n in range(8):
            for b in range(3):
                actions = list(_orders(n, b))
                legal = {order[:j] for _, order in actions for j in range(n + 1)}
                by_tail = defaultdict(set)
                by_table = defaultdict(set)
                for gold in [frozenset([-1]), *_sets(n)]:
                    queries = []

                    def ask(prefix):
                        queries.append(tuple(prefix))
                        return gold.issubset(prefix)

                    tail, stats = receipt.observe(n, list(gold), b)
                    self.assertEqual(receipt._recover(n, b, ask), tail)
                    self.assertEqual(queries[0], tuple(range(n)))
                    self.assertTrue(legal.issuperset(queries))
                    self.assertEqual(stats["calls"], len(queries))
                    self.assertEqual(stats["positions"], sum(map(len, queries)))
                    expected = [] if -1 in gold else sorted(gold, reverse=True)[: b + 1]
                    self.assertEqual(tail, expected)
                    table = tuple(_scan(order, gold) for _, order in actions)
                    actual = tuple(receipt.finish(n, tail, move) for move, _ in actions)
                    self.assertEqual(actual, table)
                    by_tail[tuple(tail)].add(gold)
                    by_table[table].add(tuple(tail))
                    self.assertEqual(stats["tail_exact"], set(tail) == gold)
                    self.assertTrue(all(type(value) is int for value in stats.values()))
                    self.assertEqual(json.loads(json.dumps(stats)), stats)
                classes = 1 + sum(comb(n, k) for k in range(1, b + 2))
                self.assertEqual(len(by_tail), classes)
                self.assertEqual(len(by_table), classes)
                self.assertTrue(all(len(keys) == 1 for keys in by_table.values()))
                for tail, possible in by_tail.items():
                    _, stats = receipt.observe(n, list(next(iter(possible))), b)
                    self.assertEqual(stats["fixed_bits"], (classes - 1).bit_length())
                    self.assertEqual(stats["tail_identified"], bool(tail) and len(possible) == 1)

    def test_group_certificates_from_transcripts(self):
        # Reconstruct the whole version space without looking at the splitter's state.
        for n in range(1, 7):
            candidates = list(_sets(n))
            for b in range(3):
                tables = {g: tuple(_scan(order, g) for _, order in _orders(n, b))
                          for g in candidates}
                for gold in candidates:
                    _, stats = receipt.observe(n, list(gold), b)
                    log = []

                    def ask(prefix):
                        result = gold.issubset(prefix)
                        log.append((tuple(prefix), result))
                        return result

                    flags = receipt._group(n, b, ask, stats["calls"])
                    self.assertEqual(len(log), stats["group_calls"])
                    self.assertLessEqual(len(log), stats["calls"])
                    self.assertEqual(sum(len(p) for p, _ in log), stats["group_positions"])
                    possible = [g for g in candidates
                                if all(g.issubset(p) == result for p, result in log)]
                    expected = len(possible) == 1, len({tables[g] for g in possible}) == 1
                    self.assertEqual(flags, expected)
                    self.assertEqual((stats["group_labels"], stats["group_actions"]), expected)
                    if not stats["group_labels"]:
                        self.assertEqual(stats["group_calls"], stats["calls"])

    def test_pool_failure_is_one_class(self):
        for n in (0, 1, 6, 50):
            tail, stats = receipt.observe(n, [-1])
            self.assertEqual((tail, stats), receipt.observe(n, [-1, *range(n)]))
            self.assertEqual(tail, [])
            self.assertEqual(receipt.finish(n, tail, []), n + 1)
            self.assertEqual(stats["reachable"], 0)
            self.assertEqual(stats["calls"], 1)
            self.assertEqual(stats["positions"], n)
            self.assertEqual(stats["sparse_index_bits"], 0)
            self.assertEqual(stats["group_labels"], 0)
            self.assertEqual(stats["group_actions"], 1)

    def test_fifty_items_and_ambiguity(self):
        for k in range(1, 51):
            tail, stats = receipt.observe(50, list(range(50 - k, 50)))
            self.assertEqual(tail, [49, 48, 47][:k])
            self.assertLessEqual(stats["calls"], 19)
            self.assertEqual(stats["fixed_bits"], 15)
            self.assertEqual(stats["sparse_size_bits"], 6)
            self.assertEqual(stats["sparse_bits"], 6 + (comb(50, k) - 1).bit_length())
            self.assertEqual(stats["tail_exact"], k <= 3)
            self.assertEqual(stats["tail_identified"], k < 3)
        self.assertEqual(receipt.observe(50, [0, 42, 49])[1]["tail_identified"], 1)

    def test_cost_extrema_for_all_fifty_item_classes(self):
        classes = max_calls = max_positions = 0
        for k in range(4):
            for subset in combinations(range(50), k):
                classes += 1
                gold = frozenset(subset or (-1,))
                lengths = []

                def ask(prefix):
                    lengths.append(len(prefix))
                    return gold.issubset(prefix)

                self.assertEqual(receipt._recover(50, 2, ask), list(reversed(subset)))
                max_calls = max(max_calls, len(lengths))
                max_positions = max(max_positions, sum(lengths))
        self.assertEqual((classes, max_calls, max_positions), (20876, 19, 787))

    def test_assumption_boundaries(self):
        def alternative(order, i):
            return min(_scan(order, {0}), _scan(order, {i}))

        for i in (1, 2):
            self.assertEqual(receipt._recover(3, 2, lambda p: i in p or 0 in p), [0])
        self.assertNotEqual(alternative((1, 0, 2), 1), alternative((1, 0, 2), 2))
        a, b = {3, 4, 5}, {3, 4, 6}
        self.assertNotEqual(receipt.observe(7, list(a))[0], receipt.observe(7, list(b))[0])
        for _, order in _orders(7, 2):
            self.assertTrue(_scan(order, a) > 5 and _scan(order, b) > 5)

    def test_reject_invalid_inputs(self):
        for n, gold, b in [(2, [], 2), (2, [2], 2), (2, [-2], 2), (51, [0], 2), (2, [0], 3)]:
            with self.assertRaises(ValueError):
                receipt.observe(n, gold, b)
        for tail, move in [([1], [0, 0]), ([], [4]), ([0, 1], []), ([2], [0, 1, 2])]:
            with self.assertRaises(ValueError):
                receipt.finish(4, tail, move)


if __name__ == "__main__":
    unittest.main()
