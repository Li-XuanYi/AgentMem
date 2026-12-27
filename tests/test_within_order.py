"""Independent checks for the matched-menu order comparison."""

from fractions import Fraction
from itertools import permutations
import json
from math import factorial
from pathlib import Path
from random import Random
import unittest

from experiments.within.design import bit
from experiments.within.order import curve, greedy_order, menu, random_curve, study, trial
from experiments.within.policy import law_of, selected
from experiments.within.study import credit, task


class CountEvents(Random):
    def __init__(self):
        super().__init__(581)
        self.draws = []

    def randrange(self, stop):
        self.draws.append(stop)
        return super().randrange(stop)


class WithinOrder(unittest.TestCase):
    def test_physical_menu_and_hidden_initial_events(self):
        for d in (2, 3):
            m = 3
            k = 2*m*d
            rows, tests = menu(m, d)
            self.assertEqual(rows, [1, 3, 6])
            for row, probe in zip(rows, tests):
                self.assertEqual(probe.row(k, d), (0,)*d + (probe.direction,))
                for secret in range(1 << m):
                    law = law_of(k, d, selected(secret, m))
                    rng = CountEvents()
                    obs = task(k, d, law, probe, rng)
                    self.assertEqual(rng.draws, [k]*32 + [2]*2**d)
                    self.assertEqual(credit(obs), bit(secret, row))
        for shape in ((1, 2), (2, 1)):
            with self.assertRaises(ValueError):
                menu(*shape)

    def test_scheduler_uses_equations_and_uniform_matches_permutations(self):
        m, d = 4, 2
        rows, tests = menu(m, d)
        shuffled = [12, 3, 1, 6]
        self.assertEqual([shuffled[i] for i in greedy_order(shuffled, d)], rows)
        sizes = trial(rows, tests, d, seed=387, length=93)
        trajectories = [curve(sizes, order) for order in permutations(range(m))]
        mean = [Fraction(sum(step), factorial(m)) for step in zip(*trajectories)]
        self.assertEqual(mean, random_curve(m, d))

    def test_saved_experiment(self):
        path = Path(__file__).resolve().parents[1] / "experiments/within/order.json"
        report = study()
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(report["per_order"], dict(sent_events=208, initial_events=256,
                                                  total_events=464, feedback_bits=64))
        self.assertEqual(report["active_bits"]["greedy"], list(range(48, 23, -3)))
        self.assertEqual(report["active_bits"]["reverse"], [48]*8 + [24])
        self.assertEqual(report["active_bits"]["uniform_exact"][4], "228/5")
