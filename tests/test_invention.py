import itertools
import unittest
from random import Random

from experiments.invention.discover import arity, fit, learn
from experiments.invention.effects import identify, histories
from experiments.invention.pulse import induce, realize, separated
from experiments.invention.sandbox import Interventions, Workspace, traces
from experiments.invention.study import stress
from experiments.invention.transfer import run as transfer


class InventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = Workspace(3, 13)
        cls.g, cls.p, cls.stats = induce(cls.world, 13)

    def test_rules_replay_on_new_names(self):
        self.assertEqual([arity(w) for w in self.g.tests], [0, 1, 2, 3])
        self.assertTrue(any(len(rule) == 3 for rule in self.g.rules.values()))
        self.assertEqual(len(self.g.births), 3)
        for h in traces(self.world.alphabet, 6, 4, 19, length=150):
            state = self.g.start(range(6))
            oracle = {}
            for j, event in enumerate(h):
                self.world.step(oracle, event)
                self.g.step(state, event)
                if j % 23 == 0:
                    state = self.g.restore(self.g.dump(state))
            for i, ids in self.g.layout(range(6)):
                self.assertEqual(self.g.value(state, i, ids), oracle.get(ids, 0))

    def test_exhaustive_pair_access(self):
        w = Workspace(2, 31)
        g, p, _ = induce(w, 31)
        ids = [k for _, k in g.layout(range(3))]
        self.assertEqual(len(ids), 10)
        for bits in range(1 << len(ids)):
            goal = {k for j, k in enumerate(ids) if (bits >> j) & 1}
            state = w.run(realize(p, goal))
            self.assertEqual({k for k, v in state.items() if v}, goal)

    def test_nonidentification_and_realizable_substitutes(self):
        report = stress(self.world, self.g, self.p, 11, pairs=1, length=256, n=5)
        self.assertEqual(report["correct"], 2)
        self.assertEqual(report["without_capture"], 1)
        self.assertEqual(report["verified_substitutes"], 14)
        self.assertEqual(report["identical_old_pairs"], 1)

    def test_credit_against_complete_enumeration(self):
        rng = Random(18)
        cases = [frozenset(c) for c in itertools.product(range(4), repeat=2)]
        cases += [False, frozenset()]
        for _ in range(200):
            a, b, u, v = rng.choices(cases, k=4)
            receipts = [(u, rng.randrange(2)), (v, rng.randrange(2))]
            valid = set()
            for mask in range(16):
                support = {i for i in range(4) if mask & (1 << i)}
                def holds(c):
                    return int(c is not False and c <= support)
                if all(holds(c) == val for c, val in receipts):
                    valid.add(holds(a) - holds(b))
            self.assertEqual(set(identify(a, b, receipts)), valid)

    def test_disallow_false_certificates(self):
        self.assertFalse(separated([0b1100, 0b1100], 15))
        self.assertTrue(separated([0b1010, 0b1100], 15))
        self.assertIsNone(fit(0b10000000, [(1, 170), (2, 204), (3, 240)], 255))
        bank = Interventions(self.world, traces(self.world.alphabet, 4, 128, 22), 1)
        with self.assertRaisesRegex(ValueError, "field budget"):
            learn(self.world.alphabet, bank, max_fields=1)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            self.g.step(self.g.start([1, 2]), (0, 4))
        with self.assertRaises(ValueError):
            self.g.restore(self.g.dump(self.g.start(range(4)))[:-1])

    def test_upgrade_preserves_only_shared_tests(self):
        from dataclasses import replace
        old = replace(self.g, tests=self.g.tests[:-1])
        state = old.start(range(4))
        state[0][1, (0,)] = 1
        current = self.g.start(range(4), old=(old, state))
        restored = self.g.restore(self.g.dump(current))
        self.assertEqual(self.g.value(restored, 1, (0,)), 1)
        self.assertIsNone(self.g.value(restored, 3, (0, 1, 2)))
        test = self.p[-1].read
        self.assertEqual(histories(self.g, self.p, restored, test, (),
                                   [(test, 0), (test, 1)]), {})

    def test_second_world(self):
        result = transfer(seeds=(1,), streams=1, length=96, delay=32)
        self.assertTrue(result["all_correct"])
        self.assertEqual(result["runs"][0]["arities"], [0, 1, 1, 2])
