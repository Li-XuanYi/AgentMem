"""Independent stable-prefix checks for the multi-chain recovery bound."""

import unittest
from itertools import combinations, permutations

from experiments.delivery_credit.many import recover


def orders(n, b):
    return {
        moved: moved + tuple(i for i in range(n) if i not in moved)
        for size in range(b + 1)
        for moved in permutations(range(n), size)
    }


def mask(items):
    return sum(1 << i for i in items)


def succeeds(chains, visible):
    return any(chain <= visible for chain in chains)


class TestMany(unittest.TestCase):
    def test_exhaustive_tables_and_query_bound(self):
        core = frozenset((0, 1))
        for q in range(2, 5):
            n = len(core) + q
            outside = range(len(core), n)
            # All exterior terms, including the empty one. Also test an
            # impossible term requiring an item beyond the end of the pool.
            terms = [frozenset(items) for size in range(q + 1)
                     for items in combinations(outside, size)]
            terms.append(frozenset((n,)))
            for b in range(1, q):
                k = len(core) + b
                actions = orders(n, b)
                cells = {frozenset(order[:k]) for order in actions.values()}
                self.assertEqual(cells, {core.union(t) for t in combinations(outside, b)})
                for s in range(1, 4):
                    with self.subTest(q=q, b=b, s=s):
                        worst = 0
                        for count in range(s + 1):
                            for family in combinations(terms, count):
                                # Vary core requirements without changing the projection.
                                chains = tuple(t | core if i % 2 else t
                                               for i, t in enumerate(family))
                                calls = self._check(n, k, b, s, actions, cells, chains)
                                worst = max(worst, calls)
                        bound = sum(b**j for j in range(s)) + s * (1 + b * q.bit_length())
                        self.assertLessEqual(worst, bound)

    def _check(self, n, k, b, s, actions, cells, chains):
        core = set(range(k - b))
        outside = set(range(k - b, n))
        calls = 0

        def ask(moved, cut, hidden):
            nonlocal calls
            calls += 1
            self.assertIn(moved, actions)
            self.assertTrue(0 <= cut <= n)
            self.assertLessEqual(len(hidden), s - 1)
            self.assertEqual(len(hidden), len(set(hidden)))
            self.assertTrue(set(hidden) <= outside.difference(moved))
            visible = set(actions[moved][:cut]).difference(hidden)
            self.assertTrue(core <= visible)
            return succeeds(chains, visible)

        result = recover(n, k, b, s, ask)
        self.assertLessEqual(len(result), s)
        for term in result:
            self.assertFalse(term & ~mask(outside))
            self.assertLessEqual(term.bit_count(), b)
        for cell in cells:
            available = mask(cell)
            predicted = any(term & available == term for term in result)
            self.assertEqual(predicted, succeeds(chains, cell), (chains, cell, result))
        return calls

    def test_failed_certificate_blocks_repeat_and_exposes_later_chain(self):
        # C = {0, 1}, b = 1. The first positive prefix needs {2, 4}.
        # Moving 4 alone fails. Hiding 4 exposes the deployable singleton 5.
        chains = ({2, 4}, {5})
        actions = orders(6, 1)
        probes = []

        def ask(moved, cut, hidden):
            prefix = set(actions[moved][:cut])
            probes.append((prefix, hidden))
            return succeeds(chains, prefix.difference(hidden))

        self.assertEqual(recover(6, 3, 1, 2, ask), (1 << 5,))
        self.assertIn(({0, 1, 4}, ()), probes)
        self.assertIn(({0, 1, 2, 3}, (4,)), probes)  # hidden outside the prefix
        self.assertTrue(succeeds(chains, {0, 1, 5}))
        self.assertEqual(recover(6, 3, 1, 2, ask, drop_failed=True), ())

    def test_one_less_permission_star(self):
        # One core item, s-1 early singleton chains, three late positions.
        # Compare each baseline reply to every possible extra b-item chain.
        for s in range(2, 5):
            n = s + 3
            early = set(range(1, s))
            for b in (1, 2, 3):
                alternatives = {frozenset(t) for t in combinations(range(s, n), b)}
                distinguished = set()
                for order in orders(n, b).values():
                    for cut in range(n + 1):
                        prefix = order[:cut]
                        for size in range(s - 1):
                            for hidden in combinations(prefix, size):
                                visible = set(prefix).difference(hidden)
                                if early & visible:  # all worlds answer yes
                                    continue
                                changed = {t for t in alternatives if t <= visible}
                                self.assertLessEqual(len(changed), 1)
                                distinguished.update(changed)
                self.assertEqual(distinguished, alternatives)


if __name__ == "__main__":
    unittest.main()
