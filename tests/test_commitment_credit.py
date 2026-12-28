"""Audit public event labels independently of the byte controllers."""
from itertools import combinations
import unittest

from experiments.commitment import credit


def orders(counts, prefix=()):
    if not sum(counts):
        yield prefix
    for i, count in enumerate(counts):
        if count:
            left = counts[:i]+(count-1,)+counts[i+1:]
            yield from orders(left, prefix+(i,))


def all_costs(seq, start, held, difference):
    if start == len(seq):
        return {(0, 0)}
    options = set()
    # Known pairs of other ranks can be cashed lazily, the first time
    # their counts would affect the current decision.
    x = seq[start]
    for b in range(held[x], -1, -2):
        after = list(held)
        if b:
            after[x] = b-1
            for cost, gain in all_costs(seq, start+1, after, difference):
                options.add((cost, gain+difference[start]))
        else:
            y = seq[start+1]
            if x != y:
                after[x] = 1
                after[y] += 1
            for cost, gain in all_costs(seq, start+2, after, difference):
                options.add((cost+int(x != y), gain))
    return options


def lazy(seq, immediate_after=(), skip_at=()):
    """No advance payment, except for a specified counterexample."""
    held = [0]*(max(seq)+1)
    singles = []
    failures = i = 0
    while i < len(seq):
        x = seq[i]
        if held[x] and i not in skip_at:
            held[x] -= 1
            singles.append(i)
            i += 1
        else:
            y = seq[i+1]
            if x != y:
                held[x] += 1
                held[y] += 1
                failures += 1
            i += 2
        if i in immediate_after:
            held = [v % 2 for v in held]
    d, _ = credit.differences(seq)
    return failures, [j+1 for j in singles if d[j]]


class TestCredit(unittest.TestCase):
    def test_all_deferral_options_and_orders(self):
        checked = 0
        for sizes in ((4, 4), (4, 2, 2), (6, 2), (4, 4, 2)):
            for seq in orders(sizes):
                v, _ = credit.differences(seq)
                top = credit.eager_failures(seq)
                options = all_costs(seq, 0, [0]*len(sizes), v)
                self.assertEqual(min(options)[0], lazy(seq)[0])
                for cost, gain in options:
                    self.assertLessEqual(cost, top)
                    self.assertEqual(top-cost, gain)
                checked += 1
        self.assertEqual(checked, 70+420+28+3150)

    def test_two_counter_stream(self):
        for seq in orders((4, 2, 2)):
            values, lag = credit.differences(seq)
            self.assertEqual(values, [n % 2 for n in lag])
            for size in (1, 2, 3):
                for chosen in combinations(range(len(seq)), size):
                    stream = ((x, i in chosen) for i, x in enumerate(seq))
                    self.assertEqual(credit.stream_total(stream), sum(values[i] for i in chosen))

    def test_even_multiplicity_is_required(self):
        with self.assertRaises(ValueError):
            credit.stream_total([(1, False)])
        with self.assertRaises(ValueError):
            credit.differences([0, 1])

    def test_gain_moves_under_intervention(self):
        seq = tuple(map("ABC".index, "ABCAABBACBCC"))
        self.assertEqual(credit.eager_failures(seq), 4)
        self.assertEqual(lazy(seq), (3, [5]))
        self.assertEqual(lazy(seq, immediate_after=(4,)), (3, [7]))

    def test_skipping_available_match_breaks_claim(self):
        seq = tuple(map("ABCD".index, "ABABACCABDDBCCDD"))
        self.assertEqual(lazy(seq)[0], 3)
        self.assertEqual(lazy(seq, skip_at=(2,))[0], 2)
        self.assertEqual(credit.eager_failures((0,1,0,1)), 1)
        self.assertEqual(lazy((0,1,0,1), skip_at=(2,))[0], 2)

    def test_same_local_event_can_have_different_gains(self):
        # Third A with a known pair is followed by a different rank.
        # AB CA was the common prefix. The next new B is even; a new D
        # would be odd. These differences need the suffix, not just A.
        first = [0, 1, 2, 0, 0, 1, 2, 0, 3, 3]
        second = [0, 1, 2, 0, 0, 3, 2, 0, 1, 3]
        self.assertEqual(credit.differences(first)[0][4], 1)
        self.assertEqual(credit.differences(second)[0][4], 0)
