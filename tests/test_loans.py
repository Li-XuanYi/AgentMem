from fractions import Fraction as F
from itertools import combinations, product
from unittest import TestCase

from experiments.refinement.allocation import infer
from experiments.refinement.frontier import address_check
from experiments.refinement.lift import kernel, plan
from experiments.refinement.loans import compile_lease, evaluate, schedule


class LeaseTests(TestCase):
    def test_all_windows_and_deadlines(self):
        chain = [((F(a, 5), F(5-a, 5)), (F(b, 5), F(5-b, 5)))
                 for a, b in [(1, 3), (2, 4), (4, 2), (3, 1)]]
        for mask in range(8):
            lease = [i+1 for i in range(3) if (mask >> i) & 1]
            for last in range(1, 5):
                cfg = compile_lease(chain, last, lease)
                self.assertLessEqual(cfg.moment, plan(chain, last).moment)
                for x in product((0, 1), repeat=4):
                    checks = [evaluate(cfg, chain, last, [i < last for i in range(4)], x, a)
                              for a in (-1, 1)]
                    self.assertEqual(checks[1][0], (-1)**sum(x[:last]))
                    self.assertEqual(checks[0][0], -checks[1][0])
                    self.assertEqual(sum(c[1] for c in checks)/2, cfg.moment)

    def test_last_flip_requires_contiguous_space(self):
        chain = [kernel(3, F(1, 3))]*8
        cheap = compile_lease(chain, 8, {5, 6, 7})
        gap = compile_lease(chain, 8, {1, 2, 3})
        self.assertEqual(gap.moment, plan(chain, 8).moment)
        self.assertLess(cheap.moment, gap.moment/20)

    def test_two_step_grid_without_path_formula(self):
        # Enumerate all private half-grid rows. First cue is constant.
        # The real-valued decoder is optimized by conditional centering.
        h = F(1, 2)
        prob = (F(0), h, F(1))
        best = None
        for a, b in product(prob, repeat=2):
            if a == b:
                continue
            outcomes = set()
            for u, v, w in product(prob, repeat=3):
                outcomes.add(tuple(h*(u*z + v*(h-z) + w*h) for z in (a*h, b*h)))
            for plus, minus in outcomes:
                if plus == minus or (minus, plus) not in outcomes:
                    continue
                bias = (plus+minus)/2
                val = 4*bias*(1-bias/h)/(plus-minus)**2
                best = val if best is None else min(best, val)
        self.assertEqual(best, plan([kernel(2, h)]*2, 2).moment)

    def test_scheduling_exhaustive(self):
        chain = [kernel(2, F(1, 2))]*5
        jobs = [(0, chain, 5, 1), (2, chain, 4, 3), (3, chain, 5, 1)]
        got, selected = schedule(jobs)
        for x, y in combinations(selected, 2):
            self.assertTrue(x.end < y.start or y.end < x.start)
        best = 0
        for grants in product(range(5), repeat=3):
            occupied = set()
            saving = 0
            for l, (offset, k, last, weight) in zip(grants, jobs):
                slots = set(range(offset+last-l, offset+last))
                if l >= last or occupied & slots:
                    break
                occupied.update(slots)
                saving += weight*(plan(k, last).moment-plan(k, last-l).moment)
            else:
                best = max(best, saving)
        self.assertEqual(got, best)

    def test_address_and_learned_deadline(self):
        self.assertEqual(address_check(4, 2)["relative_moment"], 2)
        self.assertEqual(address_check(4, 4)["noise_optimal_extras"], 16)
        self.assertEqual(infer([1, -1, 1, -1], 2), (1, (False, True, False, False), 2))
        with self.assertRaises(ValueError):
            infer([1, 1, 1, -1], 2)
