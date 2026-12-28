"""Offline checks for the MineSweeperEasy archive audit, without downloading data."""
from collections import Counter
from itertools import combinations
import json
import unittest

from experiments.obligations import teacher


class TeacherTest(unittest.TestCase):
    def test_compatibility(self):
        # A fatal first click reveals one mine but nothing about its partner.
        pairs = list(combinations(range(16), 2))
        self.assertEqual(teacher.compatible(((0, 0, -96),)), tuple(range(15)))
        # The top left clue is seen only before the next action. No clue from
        # the fatal click on square 1 is available to distinguish the two cases.
        trace = ((0, 0, 12), (2, 0, -7), (2, 1, -96))
        self.assertEqual([pairs[i] for i in teacher.compatible(trace)], [(1, 4), (1, 5)])
        for bad in (trace[:2], trace + ((0, 2, 12),),
                    ((0, 0, -7),), ((0, 0, 12), (0, 1, -96))):
            with self.assertRaises(ValueError):
                teacher.compatible(bad)

    def test_totals_and_pairing(self):
        report = json.loads(teacher.OUTPUT.read_bytes())
        self.assertEqual(report["archive_sha256"], teacher.SHA256)
        self.assertEqual(report["late_stops"], 2197)
        for mode, grouping, hits, repeats, unique in [
            ("native", "prefix_groups", 803, 10288, 90),
            ("archive", "groups", 820, 11810, 91),
        ]:
            data, groups = report[mode], report[grouping]
            self.assertEqual(data["unique_traces"], unique)
            self.assertEqual(data["duplicates"], 3000 - unique)
            self.assertEqual(data["repeated_clicks"], repeats)
            self.assertEqual(sorted(i for g in groups for i in g["boards"]), list(range(120)))
            self.assertEqual(sum(g["episodes"] for g in groups), 3000)
            sizes = Counter()
            for g in groups:
                sizes[str(len(g["boards"]))] += g["episodes"]
            self.assertEqual(sizes, data["compatible_layouts_histogram"])
            self.assertEqual(sizes["1"], data["identified"])
            self.assertEqual(data["successes"], 0)
            self.assertEqual(data["completion_rate"], 0)
            for histogram in ("steps", "opened_safe", "return_ticks"):
                self.assertEqual(sum(data[histogram + "_histogram"].values()), 3000)
            opened = sum(int(k) * v for k, v in data["opened_safe_histogram"].items())
            self.assertEqual(data["steps"], opened + repeats + hits)
            reward = opened / 14 - repeats / 24 - hits * 4 / 7
            self.assertAlmostEqual(data["mean_return"], reward / 3000)
            self.assertAlmostEqual(data["return_sum"], reward)
            ticks = sum(int(k) * v for k, v in data["return_ticks_histogram"].items())
            self.assertAlmostEqual(ticks / 168, reward)
            for prefix, target in (("", "native"), ("archive_", "archive")):
                self.assertAlmostEqual(sum(g[prefix + "return_sum"] for g in groups),
                                       report[target]["return_sum"])
                self.assertEqual(sum(g[prefix + "successes"] for g in groups), 0)
