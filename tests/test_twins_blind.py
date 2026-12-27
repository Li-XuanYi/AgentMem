"""Independent raw-event checks for experiments/twins/BLIND.md."""

import importlib.util
import json
import unittest
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path


_FILE = Path(__file__).resolve().parents[1] / "experiments" / "twins" / "blind.py"
_SPEC = importlib.util.spec_from_file_location("twins_blind", _FILE)
blind = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(blind)


BASE = (0, 0, 1, 1, 2, 2)
REFLECTED = (0, 0, 2, 2, 1, 1)


def raw_records(mapping, lengths, rare=False):
    """Run a fixed policy on raw symbols, changing only the scoring world."""
    records = Counter()
    for events in product(range(6), repeat=sum(lengths)):
        offset = 0
        for i, length in enumerate(lengths):
            block = events[offset:offset + length]
            x = sum(BASE[e] for e in block) % 3
            offset += length
            if i == 0:
                bit = x == 1
            elif rare:
                bit = bit and x == 0
            else:
                bit ^= x != 0
        hidden = sum(mapping[e] for e in events) % 3
        for q in range(3):
            action = (bit and q == 1) if rare else bit
            reward = action == (hidden == q)
            records[q, action, reward] += 1
    return records


def tv(left, right):
    size = sum(left.values())
    return Fraction(sum(abs(left[k] - right[k]) for k in left.keys() | right.keys()), 2 * size)


class TestTwinsBlind(unittest.TestCase):
    def test_exact_report(self):
        stored = json.loads(_FILE.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(blind.report(), stored)
        self.assertEqual(stored["maxima"][-1]["distinct_tables"], 11080)

    def test_two_steps_all_programs(self):
        direct = set()
        for bits in product((0, 1), repeat=9):
            counts = [0, 0, 0]
            for x, y in product(range(3), repeat=2):
                counts[(x + y) % 3] += bits[3 + 3 * bits[x] + y]
            direct.add(tuple(counts))
        self.assertEqual(len(direct), 40)
        self.assertEqual(blind.advance(blind.ROWS, 1), direct)

    def test_six_symbols_all_balanced_maps_and_unequal_blocks(self):
        lengths = (2, 1)
        reference = raw_records(BASE, lengths)
        maps = set(permutations(BASE))
        self.assertEqual(len(maps), 90)
        gaps = {m: tv(reference, raw_records(m, lengths)) for m in maps}
        self.assertEqual(gaps[REFLECTED], Fraction(8, 27))
        self.assertEqual(max(gaps.values()), blind.bounds(2)["tv_pair"])

    def test_rare_flag_and_false_positive_cost(self):
        for r in range(1, 5):
            lengths = (1,) * r
            left = raw_records(BASE, lengths, rare=True)
            right = raw_records(REFLECTED, lengths, rare=True)
            size = sum(left.values())
            rate = Fraction(1, 3 ** (r + 1))
            self.assertEqual(Fraction(left[1, True, True], size), rate)
            self.assertEqual(Fraction(right[1, True, False], size), rate)
            self.assertEqual(left[1, True, False], 0)
            self.assertEqual(right[1, True, True], 0)
            for law, gain in ((left, rate), (right, -rate)):
                correct = sum(n for (_, _, won), n in law.items() if won)
                self.assertEqual(Fraction(correct, size), Fraction(2, 3) + gain)

    def test_no_compression_outside_scope(self):
        with self.assertRaises(ValueError):
            blind.bounds(0)


if __name__ == "__main__":
    unittest.main()
