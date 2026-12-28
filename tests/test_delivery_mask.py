"""Audit MASK probes by replaying the actual moves on the original records."""

import unittest
from itertools import combinations, combinations_with_replacement, permutations
from math import comb

from experiments.delivery_credit.mask import recover


def mask(records):
    return sum(1 << i for i in records)


def legal_orders(n, b):
    return {
        moved: moved + tuple(i for i in range(n) if i not in moved)
        for size in range(b + 1)
        for moved in permutations(range(n), size)
    }


def succeeds(chains, visible):
    return any(visible & chain == chain for chain in chains)


class DeliveryMaskTest(unittest.TestCase):
    def replay(self, n, k, b, orders, chains):
        core = mask(range(k - b))
        tail = mask(range(k - b, n))
        limit = 3 + b + 2 * b * (n - k + b).bit_length()
        calls = 0

        def ask(moved, cut, hide=None):
            nonlocal calls
            calls += 1
            self.assertLessEqual(calls, limit, (n, k, b, chains))
            self.assertIsInstance(moved, tuple)
            self.assertTrue(all(type(i) is int for i in moved) and moved in orders, moved)
            self.assertTrue(type(cut) is int and 0 <= cut <= n, cut)
            visible = mask(orders[moved][:cut])
            if hide is not None:
                self.assertTrue(type(hide) is int and 0 <= hide < n, hide)
                visible &= ~(1 << hide)  # No refill, even for a short prefix.
            self.assertEqual(visible & core, core, (moved, cut, hide))
            return succeeds(chains, visible)

        found = recover(n, k, b, ask)
        self.assertIsInstance(found, tuple)
        self.assertLessEqual(len(found), 2)
        for need in found:
            self.assertIs(type(need), int)
            self.assertEqual(need & tail, need)
            self.assertLessEqual(need.bit_count(), b)
        return found

    def test_all_small_tables(self):
        for n in range(3, 7):
            # A single outside bit represents every unreachable chain. Include
            # duplicate, nested, overlapping and oversized in-pool chains.
            terms = range(1, (1 << n) + 1)
            cases = [()] + [(t,) for t in terms] + list(combinations_with_replacement(terms, 2))
            for b in range(1, n - 1):
                orders = legal_orders(n, b)
                for k in range(b + 1, n):
                    deployed = {mask(order[:k]) for order in orders.values()}
                    self.assertEqual(len(deployed), comb(n - k + b, b))
                    for chains in cases:
                        found = self.replay(n, k, b, orders, chains)
                        for visible in deployed:
                            self.assertEqual(
                                succeeds(found, visible), succeeds(chains, visible),
                                (n, k, b, chains, found, visible),
                            )

    def test_no_hide_star_bound_is_tight(self):
        for b in (1, 2, 3):
            n, k = 2 * b + 3, 2 * b
            x = k - b
            arms = [mask(a) for a in combinations(range(x + 1, n), b)]
            # Allow *all* cuts, including probes that omit part of the core.
            probes = {
                mask(order[:cut])
                for order in legal_orders(n, b).values()
                for cut in range(n + 1)
            }
            # Padding the center with b-1 core records gives equal chain lengths.
            for center in (1 << x, (1 << x) | mask(range(b - 1))):
                alternatives = [()] + [(center, arm) for arm in arms]
                witnesses = {}
                for probe in probes:
                    baseline = succeeds((center,), probe)
                    separated = [
                        alt for alt in alternatives if succeeds(alt, probe) != baseline
                    ]
                    self.assertLessEqual(len(separated), 1, (center, probe, separated))
                    if separated and probe.bit_count() == k:
                        witnesses[separated[0]] = probe
                # Each alternative requires a distinct probe on the baseline
                # path. One k-prefix per alternative also identifies the table.
                self.assertEqual(set(witnesses), set(alternatives))
                self.assertEqual(len(set(witnesses.values())), 1 + comb(n - x - 1, b))

    def test_third_chain_can_be_missed(self):
        n, k, b = 5, 2, 1
        orders = legal_orders(n, b)
        chains = (1 << 1, 1 << 2, 1 << 3)
        found = self.replay(n, k, b, orders, chains)
        deployed = {mask(order[:k]) for order in orders.values()}
        expected = {p for p in deployed if succeeds(chains, p)}
        predicted = {p for p in deployed if succeeds(found, p)}
        self.assertLess(predicted, expected)
        self.assertEqual(len(expected - predicted), 1)
