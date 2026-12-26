from itertools import product
from random import Random
from unittest import TestCase

from agentmem.join import advance, compile_contrast, fit, masses
from agentmem.loops import Cohort, discover, link


def distribution(writer):
    result = {}
    for bits in product((0, 1), repeat=len(writer)):
        target = advance(writer, bits)
        result.setdefault(target, []).append(bits)
    return result


class TestMeasurement(TestCase):
    def test_every_balanced_contrast(self):
        # Propagate actual pair probabilities under all mixed policies.
        writer = (((0, 1),), ((0, 0), (0, 1)))
        self.assertEqual(masses(writer), (.75, .25))
        for u in range(4):
            for v in range(u+1, 4):
                probe = compile_contrast(writer, u, v)
                p = masses(probe.prefix)
                self.assertGreaterEqual(probe.off_mass, p[u]*p[v])
                signed = {}
                for mode, weight in [(True, probe.mixing), (False, 1-probe.mixing)]:
                    for word in product((0, 1), repeat=3):
                        i = j = 0
                        for step, switch, a in zip(probe.prefix, probe.route, word):
                            b = a ^ (mode and switch[i][j])
                            i, j = step[i][a], step[j][b]
                        value = weight * probe.gate(i, j, mode) / 8
                        if value:
                            signed[i, j] = signed.get((i, j), 0)+value
                self.assertEqual(set(signed), set(product((u, v), repeat=2)))
                for (i, j), value in signed.items():
                    self.assertAlmostEqual(value, probe.kappa if i == j else -probe.kappa)

    def test_execute_realized_trial_and_marginals(self):
        probe = compile_contrast((((0, 1),),), 1, 2)
        rng = Random(91)
        words = [[], []]
        def send(a, b):
            words[0].append(a)
            words[1].append(b)
        scores = []
        for _ in range(10000):
            a, b, receipt = probe.run(3, rng, send)
            if receipt:
                # f(x) = (-1)^x[0] and R = A f(x).
                scores.append(receipt * a*b * (-1)**(words[0][-3]+words[1][-3]))
        self.assertTrue(scores)
        self.assertEqual(set(scores), {1})
        for word in words:
            self.assertAlmostEqual(sum(word)/len(word), .5, delta=.015)
        with self.assertRaises(ValueError):
            probe.run(1, rng, send)

    def test_all_three_bit_truth_tables(self):
        for table in product((-1, 1), repeat=8):
            def value(bits):
                return table[4*bits[0] + 2*bits[1] + bits[2]]

            def distance(probe):
                # A verifier with exact conditional expectations.
                cells = distribution(probe.prefix)
                left, right = cells[probe.left][0], cells[probe.right][0]
                tails = list(product((0, 1), repeat=3-len(left)))
                return sum((value(left+z)-value(right+z))**2 for z in tails)/len(tails)

            def calibrate(writer, i):
                return value(distribution(writer)[i][0])

            model = fit(3, distance, calibrate, gap=1)
            got = tuple(model.predict(bits) for bits in product((0, 1), repeat=3))
            self.assertEqual(got, table)

    def test_cross_depth_generation(self):
        def parity(cohort):
            labels = {sum(w) % 2 for w in distribution(cohort.writer)[cohort.target]}
            self.assertEqual(len(labels), 1)
            return labels.pop()
        def distance(probe):
            self.assertGreaterEqual(probe.cross, probe.left.mass * probe.right.mass)
            return 4 * (parity(probe.left) != parity(probe.right))
        def calibrate(c):
            return 1-2*parity(c)
        model = discover(distance, calibrate, gap=4, capacity=2)
        self.assertEqual(model.moves, ((0, 1), (1, 0)))
        self.assertEqual(model.run(1 for _ in range(10001)), -1)
        with self.assertRaises(OverflowError):
            discover(distance, calibrate, gap=4, capacity=1)

    def test_causal_coupling_can_be_strictly_weaker_than_reordering(self):
        # U requires the first coin to be 1, V requires the last coin to be 1.
        a = Cohort((((0, 1),), ((0, 0), (1, 1))), 1)
        b = Cohort((((0, 1),), ((0, 1), (0, 1))), 1)
        self.assertEqual(link(a, b).cross, .25)
        self.assertEqual(link(a, a).cross, .5)
        self.assertEqual(link(Cohort((), 0), a).cross, .5)
