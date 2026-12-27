"""Test the weak-feedback learner separately from full-table diagnostics."""

from collections import Counter
from itertools import product
import os
import unittest

from experiments.rescue.assays import exhaustive_loss, exposure, replay
from experiments.rescue.learn import candidates, verify
from experiments.rescue.refine import Planner
from experiments.rescue.negative import (
    Record, audit, decode, discover, encode, lift, profile, proofs, restrict, sinks, valid_chain,
)
from experiments.rescue.study import archive_for, new_pair
from experiments.rescue.synth import Program, score
from experiments.rescue.topology import minimum, run
from experiments.rescue.worlds import retail, sqlite_cases


class RescueTests(unittest.TestCase):
    def test_exposure_is_complete_for_common_overwrites(self):
        actions = list(product((0, 1), repeat=3))
        for values in product((0, 1), repeat=len(actions)):
            wins = dict(zip(actions, values))
            tests = exposure(actions, wins)
            for old, new in product(actions, repeat=2):
                self.assertEqual(bool(list(replay(old, new, tests))), exhaustive_loss(old, new, wins))

    def test_silent_regression(self):
        plans = list(product((0, 1), repeat=2))
        wins = {p: int(p == (0, 1)) for p in plans}
        self.assertFalse(wins[0, 0] or wins[1, 0])
        self.assertEqual(list(replay((0, 0), (1, 0), exposure(plans, wins))),
                         [(0, (0, 1), (1, 1))])

    def test_profile_projection_and_replacement(self):
        events = ((1, (42, 5)), (1, (42, 8)), (2, (5,)), (2, (8,)))
        sig = profile(42, events, 4)
        self.assertEqual(restrict(sig, 1), profile(42, events, 1))
        p = Program(0, ((((1, 0, 1), (2, 0, -1)), 1),))
        self.assertEqual(p.execute((42,), events[:-1], wire=True), (0,))
        self.assertEqual(p.execute((42,), events, wire=True), (1,))
        with self.assertRaises(ValueError):
            decode(encode([])+b"x")

    def test_credit_can_disappear_after_refinement(self):
        # The same attempted plan refutes a single shared bit, but cannot
        # tell which of two separate bits should change.
        events = ((1, (42, 7)), (1, (43, 9)), (2, (7,)))
        row = Record(tuple(profile(v, events, 2) for v in (42, 43)), (0, 0))
        archive = decode(encode([row]))
        self.assertEqual(archive, [row])
        for depth, fixed in ((1, {0: 1}), (2, {})):
            ids, edges = lift(archive, depth)
            clash, actual, paths = proofs(len(ids), edges)
            self.assertEqual((clash, actual), ([], fixed))
            self.assertTrue(all(valid_chain(edges, v, p) for v, p in paths.items()))

    def test_teaching_and_active_optima(self):
        counts = run()
        self.assertEqual(counts, {**counts, "cohort_graphs": 715, "multigraph_inputs": 236,
                                  "audit_cost_cases": 1024})
        self.assertEqual(minimum(2, [(0, 1)]*3), 3)
        self.assertEqual(minimum(2, [(0, 0), (0, 1)]), 2)
        self.assertEqual(minimum(3, [(0, 1), (1, 2), (2, 0)]), float("inf"))
        self.assertEqual(minimum(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]), 5)

    def test_no_anchor_or_inconsistent_evidence(self):
        with self.assertRaises(ValueError):
            audit((0, 0), [], 0, [(0, 1)], 1)
        with self.assertRaises(ValueError):
            sinks((0, 0), [(0, 0, 1, 0)])
        log = [(0, 0, 0, 0), (0, 1, 0, 1)]
        self.assertEqual(candidates(1, log), [])
        self.assertEqual(proofs(1, log)[0], [0])

    def test_induction_and_cross_width_sqlite(self):
        archive, n = archive_for("sqlite", 1)
        self.assertEqual(n, 36)
        self.assertEqual(len(archive), 29)
        p, trace = discover(archive)
        self.assertEqual(trace[-1]["depth"], 4)
        self.assertIsNone(verify(archive, None, cap=3, budget=0)[0])
        planner = Planner("proof")
        checked, _ = verify(archive, None, budget=0, planner=planner)
        self.assertEqual(p, checked)
        self.assertEqual(sorted(len(p) for row in planner.trace
                                for p in row.get("added_by_proof", ())), [1, 1, 4])
        report = score(p, sqlite_cases(5, 401, count=10, filler=50), wire=True)
        self.assertEqual(report["strict"], 10)

    @unittest.skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "optional pinned retail sandbox")
    def test_false_shallow_certificate_and_active_refutation(self):
        archive, _ = archive_for("retail", 8)
        p, trace = discover(archive)
        self.assertEqual(trace[-1]["depth"], 1)
        self.assertEqual(score(p, retail())["strict"], 36)
        self.assertIsNone(verify(archive, None, budget=0)[0])
        bill = Counter()
        planner = Planner("proof")
        corrected, log = verify(archive, new_pair(8, bill), planner=planner)
        self.assertEqual(len(planner.trace[-2]["added_by_proof"][0]), 3)
        self.assertEqual([row["refuted"] for row in log], [1])
        self.assertEqual(bill["trials"], 1)
        self.assertEqual(score(corrected, retail())["strict"], 64)
        self.assertEqual(score(corrected, retail(fault=True))["strict"], 36)
