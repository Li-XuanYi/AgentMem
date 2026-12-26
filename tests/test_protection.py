from itertools import product
from unittest import TestCase

from experiments.protection.audit import audit, exact
from experiments.protection.compile_checks import (
    PERM, character, compile_checker, evaluate, invert, trace_control, truth, witness, words,
)
from experiments.protection.interrupted import directions, run


class ProtectionChecks(TestCase):
    def setUp(self):
        self.effects = exact(PERM)
        self.machine = compile_checker(self.effects)

    def test_future_test_and_repair(self):
        self.assertEqual(truth((0,)), truth((1,)))
        self.assertEqual(witness(self.effects, 0, 1)[1], 1)
        machine = self.machine
        for path in product(range(4), repeat=3):
            code = None
            for x in path:
                code = machine.protect(code, 1 << x, 0)
            self.assertEqual(code & 1, int(truth(path) > 0))
            self.assertEqual(code >> 1, int(truth(path + (machine.challenge,)) > 0))
            self.assertEqual(machine.review(code, 1, 0, machine.update[code][0] ^ 1),
                             (machine.update[code][0], ()))

    def test_abstain_on_bad_evidence(self):
        for changed in (0, 3, 16):
            with self.assertRaises(ValueError):
                self.machine.protect(None, changed, 0)
        self.assertIsNone(compile_checker({**self.effects, (1, 2): 0.15}, radius=0.2))
        self.assertIsNone(compile_checker({path: 1 for path in self.effects}))
        broken = self.effects.copy()
        broken[1, 1, 1] *= -1
        self.assertIsNone(compile_checker(broken))

    def test_noiseless_inversion(self):
        means = {p: sum(character(p, x) * truth(x) for x in words(len(p))) / 4**len(p)
                 for p in self.effects}
        self.assertEqual(invert(means), self.effects)

    def test_prefix_design(self):
        self.assertEqual(sum(directions(4).values()), 1)
        report = run()
        self.assertEqual(report["population_only"][3]["reset"], "1/21")
        self.assertEqual(report["length_16"]["success"], 1)

    def test_trace_and_transfer(self):
        jobs, direct = trace_control()
        self.assertEqual(jobs, 3072)
        self.assertEqual(evaluate(direct, 16)["success"], 1)
        self.assertGreater(evaluate(direct, 8, (0, 1, 2, 3))["negative_transfer"], 0.2)

    def test_extra_state_and_equal_action_merges(self):
        report = audit()
        self.assertEqual(report["hidden_state_disagreements"], {1: 0, 2: 0, 3: 0, 4: 16})
        self.assertEqual(report["rejected"], 480)
        self.assertEqual(report["false_alarms"], 0)
