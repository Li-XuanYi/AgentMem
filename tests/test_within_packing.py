"""Exact feedback limits, including a replay with an unknown initial history."""

from bisect import bisect_right
from functools import reduce
import json
from pathlib import Path
import unittest

from experiments.within import packing
from experiments.within.design import design, primitives


class TestWithinPacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = packing.run()

    def test_reproduce_and_cross_check(self):
        path = Path(packing.__file__).with_suffix(".json")
        self.assertEqual(self.report, json.loads(path.read_text(encoding="utf-8")))
        expected = {(2, 2): (32, 12), (2, 3): (128, 11504),
                    (3, 2): (512, 52), (2, 4): (8192, None)}
        for case in self.report:
            k, d = case["k"], case["d"]
            states, spaces = expected.pop((k, d))
            self.assertEqual(case["reachable"], states)
            self.assertEqual(case["layer_ranks"], [k**j for j in range(d+1)])
            raw = case["raw_check"]
            if spaces is None:
                self.assertIsNone(raw)
            else:
                self.assertEqual(raw["spaces"], spaces)
                self.assertEqual(raw["min_reads"], case["single_task_min_reads"])
        self.assertFalse(expected)

    def test_single_and_pooled_limits(self):
        expected = {(2, 2): ([1, 3, 4], [3, 4, 4], 7),
                    (2, 3): ([1, 2, 4], [2, 8, 8], 14),
                    (3, 2): ([1, 3, 6], [6, 9, 9], 13),
                    (2, 4): ([1, 3, 6], [6, 13, 16], 31)}
        for case in self.report:
            single, pooled, full = expected[case["k"], case["d"]]
            self.assertEqual(case["single_task_min_reads"][-1], full)
            for key, want in (("single_task_min_reads", single), ("pooled_min_cap", pooled)):
                costs = case[key]
                self.assertEqual([bisect_right(costs, b)-1 for b in (1, 2, 4, 8)], [0]+want)

    def test_replay_after_hidden_prefix(self):
        # Track actual odd subwords as tuples, independently of packed bit updates.
        for case in self.report:
            k, d = case["k"], case["d"]
            atoms = primitives(k, d)
            top = case["witness_top_masks"][-1]
            family = {m for m in range(1 << len(atoms)) if any(m & t == m for t in top)}
            rows, odd = {}, {()}

            def append(e):
                nonlocal odd
                odd = odd ^ {w+(e,) for w in odd if len(w) < d}

            for e in (k-1, 0, 1, 1, 0):
                append(e)
            for m, events in packing.timeline(atoms, d, family):
                for e in events:
                    append(e)
                rows[m] = odd
            self.assertEqual(len(rows), case["single_task_min_reads"][-1])
            observed = []
            for t in top:
                effect = reduce(set.symmetric_difference, (rows[m] for m in rows if m & t == m))
                self.assertTrue(all(len(w) == d for w in effect))
                observed.append(sum(1 << sum(e*k**i for i, e in enumerate(w)) for w in effect))
            self.assertCountEqual(observed, [test.direction for test in design(k, d)])

    def test_large_cases_are_not_enumerated(self):
        with self.assertRaises(ValueError):
            packing.audit(3, 3)
