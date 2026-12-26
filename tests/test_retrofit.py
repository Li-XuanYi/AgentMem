from itertools import product
from random import Random
import unittest

from experiments.retrofit.machine import Machine, Version, bits, pair
from experiments.retrofit.study import live, reference, schedule


class RetrofitTests(unittest.TestCase):
    def test_nontrivial_parity_correction(self):
        u, v = 0b011, 0b110
        a = sum(u << (3*j) for j in bits(v))
        b = sum(v << (3*j) for j in bits(u))
        g = Machine(3, [a, b])
        self.assertEqual((g.r, g.width, g.capacity), (3, 4, 7))
        # The two column bits alone cannot recover this third parity.
        extra = Machine(3, [1 << 10])
        for n in range(6):
            for word in product(range(3), repeat=n):
                old = g.run(word)
                self.assertEqual(g.migrate(old, extra), extra.run(word))
                for w in (a, b):
                    self.assertEqual(g.answer(old, w), reference(word, w, 3))

    def test_every_binary_rule_against_full_reachability(self):
        d = 2
        # All three disjoint stages: arbitrary state, extension, restoration.
        for initial in ([], [1], [4, 2], [6], [9, 35], [2, 5, 7, 18]):
            minimal = Machine(d, initial)
            for budget in range(minimal.width, 6):
                base = minimal.reserve(budget)
                self.assertEqual(base.width, budget)
                self.assertEqual(len(base.enumerate_states()), 1 << budget)
                options = 0
                for rule in range(64):
                    both = Machine(d, [*base.space.basis, rule])
                    accessible = len(both.enumerate_states()) == (1 << budget)
                    if accessible:
                        base.check(rule)
                        options += 1
                    else:
                        with self.assertRaises(ValueError):
                            base.check(rule)
                self.assertEqual(options, 1 << base.capacity)

    def test_all_unannounced_queries_by_direct_enumeration(self):
        # Enumerate actual word-equivalence classes independently of the rank
        # formula by closing the reachable full two-symbol signatures.
        d = 2
        seen = {(0, 0)}
        todo = [((), 0, 0)]
        histories = []
        while todo:
            word, p, q = todo.pop()
            histories.append(word)
            for j in range(d):
                nxt = p ^ (1 << j), q ^ (p << (j*d))
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append((word + (j,), *nxt))
        self.assertEqual(len(histories), 32)
        rng = Random(43)
        for _ in range(14):
            g = Machine(2, [rng.randrange(64) for _ in range(rng.randrange(1, 6))])
            for w in range(64):
                pairs = {(g.run(h), tuple(reference(h + t, w, 2)
                                         for t in ((), (0,), (1,)))) for h in histories}
                if len(pairs) == len({s for s, _ in pairs}):
                    for state, outputs in pairs:
                        self.assertEqual(g.answer(state, w), outputs[0])
                else:
                    with self.assertRaises(ValueError):
                        g.check(w)

    def test_empirical_growth_and_alias(self):
        all_pairs = (1 << 9) - 1
        for n in (4, 8, 512):
            self.assertEqual(reference([0, 1, 2, 0] * (n//4), all_pairs, 3), 0)
        self.assertEqual(reference([0, 1], all_pairs, 3), 1)
        row = live(17, d=4, count=6, chunk=5, probe_length=24)
        self.assertEqual(row["hit"], 6)
        self.assertEqual(row["widths"], sorted(row["widths"], reverse=True))
        self.assertEqual(row["informative"], 16)

    def test_equal_information_separation(self):
        a, b = schedule(4, 8, True), schedule(4, 8, False)
        self.assertEqual(a["remaining"], b["remaining"])
        self.assertEqual(a["states"], [48, 24, 12])
        self.assertEqual(b["states"], [48, 40, 36])

    def test_learning_contradiction_and_dropped_state(self):
        v = Version(2)
        g = Machine(2, v.programs())
        self.assertTrue(v.observe(g, g.run([0, 1]), 1, 1))
        self.assertFalse(v.observe(g, g.run([0, 1]), 0, 0))
        with self.assertRaisesRegex(ValueError, "contradictory"):
            v.observe(g, g.run([0, 1]), 0, 1)
        small = Machine(2, [pair(0, 1, 2)])
        with self.assertRaises(ValueError):
            small.migrate(0, g)
        left = small.run([0])
        w, suffix = small.shortest_test(left, 0)
        self.assertEqual(suffix, (1,))
        self.assertNotEqual(reference((0,) + suffix, w, 2), reference(suffix, w, 2))
