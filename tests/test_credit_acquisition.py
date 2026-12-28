import unittest

from experiments.credit_tests.acquisition.policy import (
    Learner, Signature, Table, information_gain, trial)
from experiments.credit_tests.acquisition.analyze import exact


class AcquisitionTests(unittest.TestCase):
    def test_optimal_action_cannot_change(self):
        self.assertEqual(0, information_gain(.5, 1.2, 5))
        self.assertEqual(0, information_gain(.5, -.2, 5))
        self.assertAlmostEqual(information_gain(.5, .5, 2, kg=True), 1/12)

    def test_uncertainty_is_not_one_step_value(self):
        self.assertGreater(information_gain(.5, .8, 2), 0)
        self.assertEqual(information_gain(.5, .8, 2, kg=True), 0)

    def test_repeated_history(self):
        s = Signature(9)
        for x in (2, 9, 9, 9, 9):
            self.assertIsNone(s.transition(x))
        self.assertEqual(s.transition(8), (9, 2, 2, 9))

    def test_no_credit_for_an_unmade_move(self):
        a = Learner("r2", 10)
        a.update(0, (), None, 0, -.8)
        self.assertNotIn(0, a.active)
        self.assertEqual(a.tables[0].value(), -.8)
        self.assertEqual(a.tables[0].data, {})

    def test_upstream_competition(self):
        t = Table()
        t.record((1,), 0, 1, 1.)
        self.assertEqual(trial(t, 1., "r2", None)[0], 0)
        self.assertGreater(trial(t, 1., "local", None)[0], 0)

    def test_conditional_deployment_and_pairing(self):
        t = Table()
        t.record((0,), 0, 1, 1)
        t.record((1,), 3, 1, 1)
        self.assertEqual(t.policy()[0], {(0,): 0, (1,): 3})
        self.assertEqual(exact([1, 2, 3, 0]), .25)
        self.assertEqual(exact([1, -1]), 1.)
