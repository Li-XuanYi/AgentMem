from fractions import Fraction as F
from itertools import product
from math import prod
import unittest

from experiments.refinement.lift import compile_effect, kernel, multiply, plan
from experiments.refinement.study import advance, carrier


class RefinementTests(unittest.TestCase):
    def test_arbitrary_tables(self):
        old = kernel(3, F(3, 5))
        for table in product((-1, 1), repeat=4):
            self.check_table(old, table)
        for table in ([1, 0, 2, -1, 3, -5, 0, 8], [1, -2, 0, 1]*4):
            self.check_table(old, table)

    def check_table(self, old, table):
        machine = compile_effect(table, old)
        for t, step in enumerate(machine.steps):
            for transition in step:
                for i, row in enumerate(transition):
                    self.assertGreaterEqual(min(row), 0)
                    self.assertEqual(sum(row), 1)
                    rank = machine.ranks[t+1]
                    public = (sum(row[:rank+1]),) + row[rank+1:]
                    self.assertEqual(public, old[max(0, i-machine.ranks[t])])
        for word, target in zip(product((0, 1), repeat=len(machine.steps)), table):
            for a in (-1, 1):
                row = machine.distribution(a, word)
                self.assertEqual(sum(x*y for x, y in zip(row, machine.decoder)), a*target)

    def test_optimal_clock_and_centering(self):
        chain = [kernel(3, p) for p in (F(1, 5), F(3, 4), F(1, 9), F(2, 3))]
        marginals = [(1, 0, 0)]
        for mat in chain:
            marginals.append(multiply(marginals[-1], mat))
        for last in range(1, 5):
            optimal = plan(chain, last)
            costs = []
            for path in product(range(3), repeat=len(chain)):
                path = (0,) + path
                edges = [mat[path[i]][path[i+1]] for i, mat in enumerate(chain)]
                pool = marginals[last-1][path[last-1]] * prod(edges[last-1:])
                costs.append(pool*(2-pool/marginals[-1][path[-1]])/prod(edges)**2)
            self.assertEqual(optimal.moment, min(costs))
            for word in product((0, 1), repeat=4):
                metrics = [optimal.run(chain, [t < last for t in range(4)], word, a)
                           for a in (1, -1)]
                self.assertEqual(metrics[0][0], (-1)**sum(word[:last]))
                self.assertEqual(metrics[1][0], -metrics[0][0])
                self.assertEqual((metrics[0][1]+metrics[1][1])/2, optimal.moment)

    def test_last_flip_penalty(self):
        for m in (2, 3, 5):
            chain = [kernel(m, F(1, m))]*6
            self.assertEqual(plan(chain, 1).moment, 2*m**6-m)
            self.assertEqual(plan(chain, 6).moment, (2-F(1, m))*m**10)

    def test_analytic_gap_integration(self):
        old = kernel(3, F(3, 4))
        base = [1, -1, 1, 1]
        g = compile_effect(base, old)
        # Embed two gaps by expanding the target on four cue positions.
        dense = [base[2*x[1] + x[3]] for x in product((0, 1), repeat=4)]
        explicit = compile_effect(dense, old)
        for x in range(4):
            for a in (1, -1):
                z, q, up, dn = advance(g, x, a, 2, 3, .75)
                bits = (0, x & 1, 0, x >> 1)
                self.assertAlmostEqual(z*up+(q-z)*dn, float(a*explicit.average(bits)))
                for mask in (0, 1, 2, 3):
                    last = max(1, mask.bit_length()*2)
                    route = plan([old]*4, last)
                    z, q, up, dn = carrier(mask, x, a, 2, 2, 3, .75)
                    mean, second = route.run([old]*4, (0, mask & 1, 0, mask >> 1), bits, a)
                    self.assertAlmostEqual(z*up+(q-z)*dn, float(mean))
                    self.assertAlmostEqual(z*up*up+(q-z)*dn*dn, float(second))
