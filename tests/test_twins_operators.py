"""Independent checks of the event generator, accepted products and update tables."""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random
import unittest

from experiments.twins import automatic, arity, pulses, study, trial
from experiments.twins.induce import discover, calibrate
from experiments.twins.testsynth import align, boxes, choose, widths


class TestEffects(unittest.TestCase):
    def test_box_maxima(self):
        rows = ((1, 2, 0), (1, 2, 1), (1, 2, None))
        letters = range(3)
        subsets = [tuple(i for i in letters if mask >> i & 1) for mask in range(1, 8)]
        for target in letters:
            derived = boxes(rows, target, 3)
            def valid(box):
                for w in product(*box):
                    pos = 0
                    for e in w:
                        pos = rows[pos][e]
                        if pos is None:
                            return False
                    if pos != target:
                        return False
                return True
            for box in derived:
                self.assertTrue(valid(box))
            for n in range(4):
                for box in product(subsets, repeat=n):
                    if valid(box):
                        self.assertTrue(any(len(c) == n and all(len(a) <= len(b)
                                            for a, b in zip(box, c)) for c in derived))

    def test_joint_flags(self):
        a = ((0,), (1, 2))
        b = ((2, 0),)
        plan = choose(3, [a], [b])
        self.assertEqual(plan.probability, Fraction(2, 9))
        class Rank:
            def __init__(self, seq):
                self.seq = iter(seq)
            def randrange(self, _):
                return next(self.seq)
        both = 0
        for seq in product(range(3), repeat=len(plan.schedule)):
            pair, flags = plan.windows(3, Rank(seq))
            self.assertEqual(flags, tuple(all(e in slot for e, slot in zip(word, box))
                                         for word, box in zip(pair, (a, b))))
            both += int(all(flags))
        self.assertEqual(Fraction(both, 3**len(plan.schedule)), plan.probability)
        self.assertEqual(align(3, widths(a), ())[0], Fraction(2, 9))

    def test_sampled_and_unskipped(self):
        saved = json.loads(Path(study.__file__).with_name("results.json").read_text("utf-8"))
        for key, kind, skip in (("primary", "jar", True), ("primary", "residue", True),
                                ("unaccelerated", "residue", False)):
            got = study.main_case(kind, 29000, accelerated=skip)
            self.assertEqual(json.loads(json.dumps(got)), next(row for row in saved[key]
                                                               if row["kind"] == kind))
            self.assertTrue(got["exact"])
            self.assertEqual(got["held_out"]["joint"], 256)
            self.assertEqual(got["adverse"]["abstain"], 4 if kind == "jar" else 0)

    def test_failure(self):
        with self.assertRaises(OverflowError):
            discover(2, lambda p: ((0, 1), (0, 0)), 2, 2)
        with self.assertRaises(ValueError):
            calibrate(((0,),), 2, [(0, 0, 1, 0), (0, 0, 0, 0)])
        self.assertEqual(study.control("residue", "unmatched", 29000), "capacity")


class TestArity(unittest.TestCase):
    def test_every_relative_product(self):
        for case in ("cycle", "permutations"):
            w = pulses.hidden(case, 1)
            m = len(w.transitions)
            b = [tuple(i for i, x in enumerate(w.decoding) if x == u) for u in range(m)]
            for a, j, c in product(range(m), repeat=3):
                plan = (pulses.pulse(b, a, c), pulses.pulse(b, j, 0))
                val = pulses.mismatch_probability(w, plan)
                real = w.transitions[a][b[j][0]]
                base = Fraction(2*(m-1), m*m)
                truth = Fraction(2*int(real != c), m)
                self.assertEqual(val, base + (truth-base)/(m-1)**2)
                for r in (3, 4):
                    sched = arity.equation(m, 0, a, j, c, r)
                    p = arity.law(w, b, sched).get((1,)*r, 0)
                    n = 2 if real == c else Fraction(m-2, m-1)
                    self.assertEqual(m**3*p, n if r == 3 else int(real == c))

    def test_centers_and_erasure(self):
        for kind, n in (("cycle", 3), ("permutations", 1), ("binary", 2)):
            w = arity.two(13) if kind == "binary" else pulses.hidden(kind, 13)
            m = len(w.transitions)
            b = [tuple(i for i,x in enumerate(w.decoding) if x == u) for u in range(m)]
            for z in range(m):
                outcomes = arity.law(w, b, arity.identity(m, z))
                val = outcomes.get((1,)*(4 if m == 2 else 3), 0)
                self.assertEqual(val, Fraction(int(not z), 8 if m == 2 else m*m))
            table = tuple(tuple(w.transitions[i][g[0]] for g in b) for i in range(m))
            self.assertEqual(len(list(pulses.candidates(table))), n)
            erase = tuple(product(range(w.k), repeat=2))
            for a in range(m):
                sched = (pulses.pulse(b, a, 0), erase)
                self.assertEqual(pulses.mismatch_probability(w, sched), Fraction(2*(m-1), m*m))

    def test_complete_binary_laws(self):
        # After the common prefix, check balanced binary couplings
        # uniform on distinct supports of size two or four.
        from itertools import combinations
        w = arity.two(46)
        groups = [tuple(i for i,x in enumerate(w.decoding) if x == j) for j in (0, 1)]
        flipped = groups[::-1]
        for r in (2, 3):
            for symbols in product((False, True), repeat=r):
                possibilities = list(product(*[(0, 1) if active else (None,) for active in symbols]))
                for n in (2, 4):
                    for tick in combinations(possibilities, n):
                        if all(col.count(1)*2 == n or col[0] is None for col in zip(*tick)):
                            self.assertEqual(arity.law(w, groups, (tick,)),
                                             arity.law(w, flipped, (tick,)))
        pulse = (tuple((None, a, b, a ^ b) for a, b in product(range(2), repeat=2)),)
        self.assertNotEqual(arity.law(w, groups, pulse), arity.law(w, flipped, pulse))

    def test_automatic(self):
        for name, width in (("binary", 4), ("cycle", 3), ("permutations", 2)):
            row = automatic.run(name, 29900)
            self.assertTrue(row["correct"])
            self.assertEqual(max(row["trials"]), width)
        self.assertTrue(arity.run("cycle", 29500, 4, 648, raw=True)["correct"])

    def test_binomial_edges(self):
        rng = Random(321)
        for p in (Fraction(0), Fraction(1), Fraction(3, 8), Fraction(1, 11)):
            self.assertLess(abs(pulses.binomial(rng, 100000, p) - 100000*p), 700)
