import unittest
from itertools import product

from experiments.recheck.audit import check_joint, repair, verify
from experiments.recheck.learn import Policy, Program, Search, programs
from experiments.recheck.signal import optimum
from experiments.recheck.scan import classify
from experiments.recheck.upgrade import conflict, install, renewable, run
from experiments.recheck.world import Trials


class TestRepair(unittest.TestCase):
    last = Policy((0, 0), (1, 0), 1)
    direct = Policy((0, 1), (0, 1), 2)
    flip = Policy((0, 1, 3, 2), (2, 3, 1, 0), 10)

    def test_failure(self):
        trials = Trials(17)
        with self.assertRaises(ValueError):
            Search(trials.prepare, limit=2).identify(())

    def test_closure(self):
        trials = Trials(17)
        learner = Search(trials.prepare, checks=96)
        model, changes = learner.fit(7)
        self.assertEqual(model, Program.unpack(model.pack()))
        policies, pairs = verify(model, trials.order)
        self.assertEqual(pairs, [12, 20])
        self.assertEqual(policies, [self.direct, self.last, self.flip])
        self.assertEqual(repair(policies)["reachable"], [8, 8])
        for left, right, suffix, a, b in changes:
            self.assertNotEqual(a, b)
            self.assertEqual(model.choices[model.state(left + suffix)], a)
            self.assertEqual(model.choices[model.state(right + suffix)], b)

    def test_certificate(self):
        self.assertEqual(conflict(self.last, self.flip), (0,))
        joint = install(self.last, self.direct)
        old = Policy(joint.a, joint.b, 3)
        self.assertIsNone(conflict(old, self.flip))
        r, a, b = renewable(old, self.flip)
        for u in range(2):
            for bits in product((0, 1), repeat=5):
                w = (r,) + sum(((a, b)[x] for x in bits), ())
                base = (r,) + a * 5
                self.assertEqual(run(old, u, w), run(old, u, base))
                self.assertEqual(self.flip.read(run(self.flip, u, w)),
                                 self.flip.read(run(self.flip, u, base)) ^ (sum(bits) % 2))
        self.assertIsNone(renewable(old, self.direct))

    def test_all_switches(self):
        for p in (self.flip, self.direct):
            self.assertEqual(classify(self.last, p)[0], "lost")
            name, table = classify(p, self.last)
            self.assertEqual(name, "at_most_one")
            self.assertTrue(all(last == expected for _, last, expected in table))
        for p, q in ((self.direct, self.flip), (self.flip, self.direct)):
            name, (u, v, ref, alt) = classify(p, q)
            self.assertEqual(name, "linear")
            for i in range(11):
                left = ref * 11
                right = ref * i + alt + ref * (10-i)
                self.assertEqual(run(p, u, left), run(p, v, right))
                self.assertNotEqual(q.read(run(q, u, left)), q.read(run(q, v, right)))

    def test_shared(self):
        joint = install(self.last, self.flip)
        self.assertEqual(len(joint.a), 6)
        self.assertEqual(check_joint(joint, [1, 2]), 8)

    def test_clockless(self):
        p = Policy((1, 0, 2), (0, 2, 1), 0)
        for n in range(1, 6):
            for q in range(min(n, 2) + 1):
                for adaptive in (True, False):
                    self.assertEqual(optimum(p, n, q, adaptive), .75 ** ((n-q)//2))
        for f in programs(2):
            self.assertEqual(optimum(f, 3, 2), 0)
        for n in range(1, 7):
            self.assertEqual(optimum(self.flip, n, 0), 1)
