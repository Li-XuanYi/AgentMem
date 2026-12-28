import json
import unittest
from itertools import product

from experiments.loops.contrast import contrast, summarize


def pair(rewards=(1.0, 0.5, 0.0, 0.5), successes=(1, 1, 0, 1), **fields):
    row = dict(seed=1, op="turn", verb="goto", same=True, clean=True, gap=0)
    row.update(fields)
    arms = ("active_skip", "active_keep", "sham_skip", "sham_keep")
    for arm, reward, success in zip(arms, rewards, successes, strict=True):
        row[arm] = dict(reward=reward, success=success, steps=12, trace=object())
    return row


class TestContrast(unittest.TestCase):
    def test_strict_directions_and_interaction(self):
        self.assertEqual(contrast(pair()), dict(
            da=0.5, ds=-0.5, interaction=1.0, flip=True, reverse=False,
            value=0.25, success_flip=True,
        ))
        reverse = contrast(pair((0, 1, 1, 0.5), (0, 1, 1, 1)))
        self.assertTrue(reverse["reverse"])
        self.assertFalse(reverse["flip"])
        self.assertEqual(reverse["interaction"], -1.5)
        for tied in ((1, 1, 0, 1), (1, 0, 1, 1), (1, 1, 1, 1)):
            result = contrast(pair(tied))
            self.assertFalse(result["flip"] or result["reverse"])
            self.assertEqual(result["value"], 0.0)

    def test_success_uses_all_four_outcomes_independently_of_reward(self):
        for outcomes in product((0, 1), repeat=4):
            result = contrast(pair((1, 1, 0, 1), outcomes))
            self.assertEqual(result["success_flip"], outcomes == (1, 1, 0, 1))

    def test_value_matches_expected_returns_and_absolute_difference_identity(self):
        for rewards in product((0.0, 0.1, 0.75, 1.0), repeat=4):
            a_skip, a_keep, s_skip, s_keep = rewards
            aware = (max(a_skip, a_keep) + max(s_skip, s_keep)) / 2
            fixed = max(a_skip + s_skip, a_keep + s_keep) / 2
            result = contrast(pair(rewards))
            da, ds = result["da"], result["ds"]
            self.assertAlmostEqual(result["value"], aware - fixed)
            self.assertAlmostEqual(result["value"], (abs(da) + abs(ds) - abs(da + ds)) / 4)

    def test_subsets_gap_edges_and_grouping(self):
        rows = [
            pair(gap=15),
            pair(gap=16),
            pair(gap=32, op="pickup", verb="pickup"),
            pair((0, 1, 1, 0), (0, 1, 1, 1), gap=64),
            pair((1, 1, 1, 1), (1, 1, 1, 1), gap=80, op="pickup"),
            pair(same=False, gap=90),
            pair(clean=False, gap=100),
        ]
        report = summarize(iter(rows))
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        self.assertEqual(report["all"]["n"], 7)
        self.assertEqual(report["clean"]["n"], 6)
        self.assertEqual(report["clean_other"]["n"], 1)
        self.assertEqual(report["clean_same"], dict(
            n=5, flip=3, reverse=1, success_flip=3,
            mean_value=0.25, max_gap=80, max_flip_gap=32,
        ))
        self.assertEqual(report["clean_same_gap16"]["n"], 4)
        self.assertEqual(report["clean_same_gap32"]["n"], 3)
        self.assertEqual(report["clean_same_gap64"]["n"], 2)
        self.assertIsNone(report["clean_same_gap64"]["max_flip_gap"])
        self.assertEqual(report["by_verb"]["goto"]["n"], 4)
        self.assertEqual(report["by_op"]["pickup"]["n"], 2)
        self.assertEqual(report["by_verb_op"]["goto"]["pickup"]["n"], 1)

    def test_empty_and_zero_gap(self):
        report = summarize([])
        self.assertEqual(report["all"], dict(
            n=0, flip=0, reverse=0, success_flip=0,
            mean_value=None, max_gap=None, max_flip_gap=None,
        ))
        self.assertEqual(report["by_verb_op"], {})
        self.assertEqual(summarize([pair()])["all"]["max_flip_gap"], 0)
