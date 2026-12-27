from fractions import Fraction as F
from itertools import combinations, product
from random import Random
import unittest

from experiments.panels.certificate import certify
from experiments.panels.discover import marker
from experiments.panels.direct import run as sample_jobs
from experiments.panels.exhaust import run as census
from experiments.panels.leak import compare, programs
from experiments.panels.laws import atoms, diameter, laws, panel, propagation, quality
from experiments.panels.plan import compile_tests, evaluate, orders, scores, stage
from experiments.panels.transfer import Uncertain, correct, fit_column, invent, sign


class PanelTests(unittest.TestCase):
    def test_diameter_witnesses(self):
        for n in range(3, 13):
            for p in (F(0), F(1, 8), F(1, n-1), F(1, 3), F(2, 5), F(1, 2)):
                pair = laws(n, p)
                for weights in pair:
                    self.assertEqual(sum(weights), 1)
                    self.assertGreaterEqual(min(weights), 0)
                    self.assertEqual(sum(i*w for i, w in enumerate(weights)), n*p)
                    self.assertEqual(sum(i*(i-1)*w for i, w in enumerate(weights)), n*(n-1)*p*p)
                self.assertEqual(quality(pair)[0], diameter(n, p))
        self.assertEqual(diameter(4, F(1, 3)), 1)
        self.assertEqual(diameter(4, F(2, 5)), F(24, 25))
        self.assertEqual(diameter(5, F(2, 5)), 1)

    def test_all_bases(self):
        result = certify()
        self.assertTrue(result["passed"])
        self.assertEqual(result["bases"], 4368)
        self.assertEqual(result["nonsingular_bases"], 3008)

    def test_pair_law_and_sampler(self):
        for p in (F(1, 5), F(1, 3), F(9, 20)):
            c = panel(4, p, "decision")
            for s, weights in enumerate(laws(4, p)):
                pmf = atoms(weights)
                self.assertEqual(sum(pmf), 1)
                self.assertEqual(tuple(sum(pmf[:i+1])*c.scale for i in range(16)), c.cdf[s])
                for i, j in combinations(range(4), 2):
                    for a, b in product((0, 1), repeat=2):
                        actual = sum(v for w, v in enumerate(pmf)
                                     if (w >> i) & 1 == a and (w >> j) & 1 == b)
                        self.assertEqual(actual, (p if a else 1-p)*(p if b else 1-p))

    def test_decision_vs_learning(self):
        p = F(1, 5)
        hold = quality(propagation(4, p, 6, "decision"))
        rare = quality(propagation(4, p, 6, "rare"))
        self.assertEqual(hold[0], F(9, 25)**6)
        self.assertGreater(hold[0], rare[0])
        self.assertGreater(rare[1], 12*hold[1])
        self.assertEqual(propagation(4, p, 6, "rare")[1][2], F(6, 25)**6)
        self.assertEqual(propagation(4, p, 6, "rare")[0][2], 0)
        for mode in ("rare", "decision"):
            table = panel(4, p, mode)
            for initial in (0, 1):
                pmf = atoms(laws(4, p)[initial])
                for _ in range(5):
                    a, b = map(atoms, laws(4, p))
                    mix = sum(prob for j, prob in enumerate(pmf) if table.read(j))
                    pmf = tuple((1-mix)*x + mix*y for x, y in zip(a, b))
                self.assertEqual(pmf, atoms(propagation(4, p, 6, mode)[initial]))

    def test_order_and_cut(self):
        result = orders(6)
        early, late = result["noisy_first"], result["noisy_last"]
        self.assertEqual(early["best_tv"], late["best_tv"])
        self.assertEqual((early["cut"], late["cut"]), (6, 12))
        self.assertGreater(early["info"], 30*late["info"])
        for h in range(1, 5):
            choices = [stage(laws(4, p)) for p in (F(1, 5), F(3, 10), F(2, 5))]
            for schedule in product(choices, repeat=h):
                report = compile_tests(schedule)
                self.assertGreaterEqual(quality(evaluate(report))[1], max(scores(schedule))/4)
                tv = F(1)
                for d, _ in schedule:
                    tv *= d.value
                self.assertEqual(quality(evaluate(compile_tests(schedule, h)))[0], tv)

    def test_fresh_match(self):
        c = panel(4, F(1, 3), "decision")
        rng = Random(77)
        for word in product(range(4), repeat=3):
            flags = 0
            for i, event in enumerate(word + (3,)*100):
                flags = marker(c, (0, 1, 2), flags, i, event, rng)
            self.assertEqual(c.read(flags), int(word == (0, 1, 2)))

    def test_generated_program(self):
        calls = []
        def exact(t):
            calls.append(t)
            return tuple(correct(x, t) for x in range(8))
        fitted = invent(8, (0, 1), exact)
        self.assertEqual(len(calls), 5)
        self.assertEqual(len(fitted.next_state), 4)
        self.assertEqual(fitted.tests, ((), (0,)))
        for s in product((0, 1), repeat=8):
            for x in range(8):
                self.assertEqual(fitted.run(x, s), correct(x, s))
        with self.assertRaises(OverflowError):
            invent(8, (0, 1), exact, limit=1)

    def test_projection_uses_only_observed_counts(self):
        for mode in ("rare", "decision"):
            rows = propagation(4, F(1, 5), 3, mode)
            for bits in product((-1, 1), repeat=4):
                summaries = []
                for r in (1, 2, 3):
                    expected = [[sum(rows[int(sign(r, x)>0)][i]*(4+3*y*t)*25**3
                                     for x, t in enumerate(bits)) for y in (-1, 1)] for i in range(5)]
                    summaries.append(expected)
                self.assertEqual(fit_column(rows, summaries), bits)

    def test_all_short_controllers(self):
        results = census()
        self.assertEqual(results["total"], 3072)
        self.assertEqual(results["matching"], 22)
        self.assertEqual(results["worst"]["order"], "MMM")

    def test_leakage_and_schedule(self):
        for p in (F(1, 100), F(1, 10000)):
            a, _ = programs(p)
            self.assertEqual(stage(a.rows)[1].value, 0)
        self.assertGreater(compare(F(1, 100), 4)["weight_two_only_ratio"], 1)
        later = compare(F(1, 100), 12)
        self.assertLess(later["weight_two_only_ratio"], .01)
        self.assertEqual(later["weight_two_suffix"], 3)

    def test_no_evidence_no_new_concept(self):
        rows = propagation(4, F(1, 5), 3, "rare")
        with self.assertRaises(Uncertain):
            fit_column(rows, [[[1, 1]]*5]*3, delta=.05)
        large = [[(0, 100_000_000) if w == 2 else (0, 0) for w in range(5)]]
        # Exact sampling parameters are a premise of the confidence bound.
        self.assertEqual(fit_column(rows, large, delta=.05), (1, -1))
        self.assertLessEqual(sample_jobs("rare", jobs=8)["jobs"], 5*7*8)
