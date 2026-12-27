"""Independent small checks for active credit and live state deletion."""

from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import unittest

from experiments.within.compiler import Machine, apply, known
from experiments.within.design import Equations, bit, design, independent, signature
from experiments.within.policy import intervention, law_of, selected, study as policy_study
from experiments.within.release import mismatch, obligations, request
from experiments.within.study import absorb, calibration, credit, task


ROOT = Path(__file__).resolve().parents[1] / "experiments" / "within"


def brute(k, d, word):
    rows = []
    for n in range(d+1):
        levels = 0
        for sample in combinations(range(len(word)), n):
            ix = sum(word[p]*k**i for i, p in enumerate(sample))
            levels ^= 1 << ix
        rows.append(levels)
    return tuple(rows)


class Within(unittest.TestCase):
    def test_signature_and_operators(self):
        for n in range(6):
            for letters in product(range(3), repeat=n):
                self.assertEqual(signature(3, 4, letters), brute(3, 4, letters))
        for k, d in ((1, 1), (1, 5), (2, 5), (2, 6), (3, 4), (4, 4)):
            pivots = {}
            for op in design(k, d):
                self.assertTrue(independent(pivots, op.direction))
                self.assertEqual(op.row(k, d), (0,)*d+(op.direction,))
            self.assertEqual(len(pivots), k**d)

    def test_credit_and_triggers(self):
        rng = Random(37)
        law = rng.getrandbits(27)
        eq = Equations()
        old = Machine(3, 3, eq)
        self.assertEqual(old.size, 39)
        for t in design(3, 3):
            result = task(3, 3, law, t, rng)
            self.assertEqual(credit(result), bit(law, t.direction))
            absorb(eq, 3, 3, t, result)
            new = Machine(3, 3, eq)
            update = old.migration_to(new)
            word = [rng.randrange(3) for _ in range(90)]
            value = new.run(word)
            self.assertEqual(value, apply(update, old.run(word)))
            self.assertEqual(new.unpack(new.pack(value)), value)
            prediction = new.answer(value)
            self.assertIn(prediction, [None, bit(law, signature(3, 3, word)[-1])])
            old = new
        self.assertEqual(eq.solution(), law)
        self.assertTrue(calibration(seeds=1)[3]["law_correct"])

    def test_all_possible_merges(self):
        k = d = 2
        eq = Equations()
        eq.add(3, 1)
        system = Machine(k, d, eq)
        options = []
        for law in range(16):
            if bit(law, 3) == 1:
                real = known(k, d, law)
                options.append((law, system.migration_to(real), real))
        states = sorted(system.reachable())
        for x, y in product(states, repeat=2):
            status, tests, rows = request(system, eq, x, y, 4)
            self.assertNotEqual(status, "insufficient")
            for law, mapping, real in options:
                a, b = apply(mapping, x), apply(mapping, y)
                if status == "measure":
                    path = mismatch(rows, [bit(t.direction, law) for t in tests])
                    self.assertEqual(path is None, a == b)
                    if path is not None:
                        self.assertNotEqual(real.answer(real.run(path, a)),
                                            real.answer(real.run(path, b)))
                else:
                    self.assertEqual(status == "already", a == b)
            self.assertEqual(bool(obligations(system, x, y)), x != y)

    def test_strict_threshold(self):
        # Both laws explain every legal <=7 sample design, and differ on the
        # three-letter conjunction. Below verify the upper-bound basis only.
        eq = Equations()
        for t in design(3, 3):
            if len(t.fragments) <= 7:
                eq.add(t.direction, 0)
        self.assertEqual(len(eq.pivots), 26)
        alternatives = eq.alternatives(signature(3, 3, (0, 1, 2))[-1])
        self.assertEqual(set(alternatives), {0, law_of(3, 3, 1)})
        m = Machine(3, 3, eq)
        u, v = m.initial, m.run([0])
        self.assertEqual(request(m, eq, u, v, 7)[0], "insufficient")
        status, tests, rule = request(m, eq, u, v, 8)
        self.assertEqual(status, "measure")
        self.assertEqual([len(t.fragments) for t in tests], [8])
        self.assertIsNone(mismatch(rule, [0]))
        self.assertEqual(len(mismatch(rule, [1])), 2)

    def test_coupled_credit_and_replay(self):
        for secret in range(4):
            law = law_of(8, 2, selected(secret, 2))
            for row in range(1, 4):
                op = intervention(2, 2, row)
                self.assertEqual(bit(op.direction, law), bit(row, secret))
        self.assertEqual(policy_study(), json.loads((ROOT/"policy.json").read_text("utf-8")))
        study = json.loads((ROOT/"results.json").read_text("utf-8"))
        audit = json.loads((ROOT/"audit.json").read_text("utf-8"))
        self.assertEqual(study["comparison"]["by_cap"]["4"]["clean_certified"],
                         audit["lengths"]["even"]["certified"])
        self.assertEqual(audit["lengths"]["all_odd"]["certified"], 0)
