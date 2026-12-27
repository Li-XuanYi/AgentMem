from pathlib import Path
from fractions import Fraction
import json
import unittest

from experiments.faults import audit, boundary, census, horizon


def saved(name):
    return json.loads(Path(audit.__file__).with_name(name+".json").read_text("utf8"))


class BoundaryTests(unittest.TestCase):
    def test_complete_census(self):
        from_scripts = json.loads(json.dumps(census.study()))
        self.assertEqual(from_scripts, saved("census"))
        self.assertEqual(sum(r["feasible_one"] for r in from_scripts.values()), 210)

    def test_diagnostic(self):
        r = boundary.study()
        self.assertEqual(json.loads(json.dumps(r)), saved("boundary"))
        self.assertEqual(r["minimum"]["min_complete"], 4)
        self.assertEqual(r["ablation"]["rank"], 3)
        self.assertEqual(r["ablation"]["with_joint"], 4)
        self.assertEqual(r["ablation"]["unrestricted_width_one_span"], 16)
        estimates = r["unbalanced"]
        self.assertAlmostEqual(sum(estimates["estimated_mass"]), 1., places=4)
        self.assertLess(max(abs(x-y) for x, y in zip(estimates["normalized"], estimates["rates"])), .04)

    def test_horizon_recurrence(self):
        self.assertEqual(list(horizon.exact(14)), saved("horizon")[:14])
        for m in range(1, 7):
            best = max(Fraction(sum(row)**2, 4*(4**m-b*b))
                       for b, *row in audit.checked_moments(m) if abs(b) < 2**m)
            self.assertEqual(best, horizon.formula(m))

    def test_horizon_gaps(self):
        for m in range(1, 256):
            n = 1 << m
            v = horizon.formula(m)
            self.assertLess(v, horizon.formula(m+1))
            if not m % 2:
                self.assertEqual(Fraction(1, 4)+v/2, horizon.formula(m+1))
            else:
                q = Fraction(2*n-1, 3*n)
                self.assertEqual(q/(2-q), horizon.formula(m+1))
                self.assertTrue(q < 1/(1+v) < q+Fraction(2, n))
                self.assertEqual((q*n) % 2, 1)
