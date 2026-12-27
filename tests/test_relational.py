"""Independent checks of relation discovery, update guards and archive repair."""

import os
from itertools import product, combinations
from functools import lru_cache
from math import comb
import unittest

from experiments.relational.finite import fit, step
from experiments.relational.retail import ACTIONS, STATES, moves, run

try:
    import numpy as np
except ImportError:
    np = None


class DiscreteTests(unittest.TestCase):
    def test_small_exact_decision_trees(self):
        # Exhaust every signed matching and every possible original-pair
        # question, solving the best worst-case tree independently of recover.
        for r in range(2, 6):
            edges = list(combinations(range(r), 2))
            masks = []
            for size in range(r//2+1):
                for picked in combinations(range(len(edges)), size):
                    if len({x for i in picked for x in edges[i]}) != 2*size:
                        continue
                    for signs in product((-1, 1), repeat=size):
                        vals = dict(zip(picked, signs))
                        masks.append((size, tuple(vals.get(i, 0) for i in range(len(edges)))))

            @lru_cache(None)
            def depth(group):
                if len(group) == 1:
                    return 0
                best = len(edges)
                for i in range(len(edges)):
                    children = [tuple(row for row in group if row[i] == v) for v in (-1, 0, 1)]
                    if max(map(len, children)) < len(group):
                        best = min(best, 1+max(depth(c) for c in children if c))
                return best

            for s in range(r//2+1):
                self.assertEqual(depth(tuple(v for n, v in masks if n >= s)), comb(r, 2)-s*(s-1))

    @unittest.skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "optional pinned sandbox")
    def test_protection_of_success_is_insufficient(self):
        from experiments.relational.protect import run as compare
        result = compare()
        self.assertEqual(result["training"]["protected"]["feasible"], 2)
        self.assertEqual(result["training"]["no_more_harm"]["feasible"], 1)
        t = result["evaluation"]
        for mode in t.values():
            self.assertEqual(mode["protected"]["regressed"], 0)
            self.assertEqual(mode["protected"], mode["fixed_xor"])
            self.assertEqual(mode["direct_refit"], mode["no_more_harm"])
            self.assertEqual(mode["direct"]["solved"], mode["no_more_harm"]["solved"])
        self.assertGreater(t["stale"]["protected"]["duplicate_attempts"],
                           t["stale"]["direct"]["duplicate_attempts"])

    def test_legal_cancel_and_repeated_receipt(self):
        def plan(state):
            return tuple(int(u == "p") for u in state)
        rewards = {s: [int(a == plan(s)) for a in ACTIONS] for s in STATES}
        value, w, dec, rules = fit(rewards, moves())
        self.assertEqual(value, 18)
        for s, j in product(STATES, range(2)):
            self.assertEqual(ACTIONS[dec[w[s], j, s[j]]], plan(s))
        for event, transitions in moves().items():
            for s, t in transitions.items():
                self.assertEqual(step(rules, w[s], event, lambda j: s[j]), w[t])
                new = step(rules, w[s], event, lambda j: None)
                self.assertEqual(new, None if event[1] == "refresh" else w[t])

    @unittest.skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "optional pinned sandbox")
    def test_two_orders(self):
        t = run()["test"]
        for results in t.values():
            self.assertEqual(results["fixed_relation"], results["learned"])
            self.assertEqual(results["two_bits"]["solved"], results["two_bits"]["n"])
        self.assertEqual(t["none/history"]["learned"]["solved"], 72)
        self.assertEqual(t["none/stale"]["learned"]["solved"], 24)
        self.assertEqual(t["refresh/history"]["no_guard"]["unresolved"], 96)


@unittest.skipIf(np is None, "optional numpy")
class PairTests(unittest.TestCase):
    def test_check_vs_direct(self):
        from experiments.relational.stress import one
        for drift in (True, False):
            for policy in ("direct", "checked"):
                result = one(3, drift, 0., policy, steps=64)
                self.assertEqual(result["refused"] + result["wrong"], 0)
                self.assertEqual(result["queries"], 72 if policy == "direct" else 73 if drift else 42)

    def test_all_ranks_and_rotations(self):
        from experiments.relational.repair import bound, recover
        rng = np.random.default_rng(10)
        for m in range(1, 6):
            for r in range(2*m+1):
                y = rng.normal(size=(14, r)) @ rng.normal(size=(r, 2*m))
                b = y[:, ::2] @ y[:, 1::2].T
                h = b-b.T
                pred, log = recover(y @ y.T, m, lambda i, j: h[i, j])
                self.assertLessEqual(len(log), bound(r, m))
                self.assertTrue(np.allclose(pred, h))
                self.assertTrue(all(i != j for i, j, _ in log))

    def test_adversary_on_orthogonal_jobs(self):
        from experiments.relational.repair import bound, recover
        # Pair the final 2s jobs only. The algorithm reads isolated vertices first.
        for m in range(1, 8):
            for r in range(1, 2*m+1):
                s = max(0, r-m)
                h = np.zeros((r, r))
                for i in range(r-2*s, r, 2):
                    h[i, i+1], h[i+1, i] = 1., -1.
                pred, log = recover(np.eye(r), m, lambda i, j: h[i, j])
                self.assertEqual(len(log), bound(r, m))
                self.assertEqual(len(log), comb(r, 2)-s*(s-1))
                self.assertTrue(np.allclose(pred, h))

    def test_too_few_queries_or_invalid_scores(self):
        from experiments.relational.repair import recover
        with self.assertRaises(RuntimeError):
            recover(np.eye(4), 2, lambda *_: 0., limit=2)
        for invalid in (2., float("nan"), 0.):
            with self.assertRaises(ValueError):
                recover(np.eye(2), 1, lambda *_: invalid)

    def test_one_tool_hides_drift(self):
        from experiments.relational.study import trial
        a = trial(steps=128, drift=True, guard=False)
        b = trial(steps=128, drift=True)
        self.assertTrue(a["passed_lift"])
        self.assertLess(a["correct"], a["held_pairs"])
        self.assertEqual(b["held_pairs"], b["correct"])
        self.assertEqual(len(b["program"]), 12)
        self.assertLess(b["factor_error"], 1e-7)
        with self.assertRaisesRegex(RuntimeError, "spanning"):
            trial(r=6, drift=True, steps=0)

    def test_late_drift_and_refusal_to_overfit(self):
        from experiments.relational.study import train, trial
        from experiments.relational.compiler import validate_or_expand
        t = trial(steps=128, r=8)
        self.assertEqual(t["checks"], 6)
        self.assertLess(t["factor_error"], 1e-7)
        h = np.kron(np.eye(3), np.array([[0., 1.], [-1., 0.]]))
        h2 = h.copy()
        h2[-2:, -2:] *= -1
        g = np.eye(6)
        p = train([h, h], g)
        other = h2 @ h.T
        new, _, anchors, extra = validate_or_expand(
            p, g, h, 3, lambda i: other[i, i], lambda i, j: h2[i, j])
        self.assertEqual(anchors, [0, 2, 4])
        self.assertEqual(len(extra), 9)
        self.assertEqual(len(new.tests), 4)
        with self.assertRaises(RuntimeError):
            validate_or_expand(p, g, h, 3, lambda i: other[i, i],
                               lambda i, j: h2[i, j], cap=2)
