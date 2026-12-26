from itertools import product
from unittest import TestCase, skipUnless
from importlib.util import find_spec

from agentmem.recode import compile_plan, deadline, parity


class ParityCheck(TestCase):
    def test_conflict_witness(self):
        sol, certificate = parity([1, 2, 3], [0, 0, 1])
        self.assertIsNone(sol)
        self.assertEqual(certificate, 7)
        self.assertEqual(parity([1, 2, 3], [1, 0, 1]), (1, 0))


@skipUnless(find_spec("scipy"), "requires the studies extra")
class RecodeChecks(TestCase):
    def test_late_query(self):
        words = list(product((0, 1), repeat=2))
        goals = [[1., -.5, .5, -.25], [.5, .5, .25, .25]]
        plan = deadline(words, goals)
        self.assertEqual(plan.reveal, 1)
        self.assertAlmostEqual(plan.gain, 1.)
        for q, row in enumerate(goals):
            for w, g in zip(words, row):
                self.assertAlmostEqual(plan.response(w, q), g)
        self.assertFalse(compile_plan(words, goals, 2).gain)
        plan = compile_plan(words, goals[:1], 2)
        for w, g in zip(words, goals[0]):
            self.assertAlmostEqual(plan.response(w, 0), plan.gain*g)

    def test_protect_and_refuse(self):
        from agentmem.charter import protect
        import numpy as np
        g = np.array([[1., 1., 1.], [.25, 1., 1.]])
        c = protect(g, .25)
        self.assertAlmostEqual(c.guarantee, .5)
        for h in [g, g*np.array([[-1., 1., -1.]])]:
            p = c.finish(h)
            self.assertGreaterEqual(p.gain+1e-9, c.guarantee)
            for i, j in np.ndindex(g.shape):
                self.assertAlmostEqual(p.response(((i, j), i, j), 0)/p.gain, h[i, j])
        self.assertEqual(len(c.finish(np.ones_like(g)).conflict), 4)
