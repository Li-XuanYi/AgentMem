"""Hold the empirical policy, the exact flow result and the LP apart."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random
import unittest

from experiments.witness import bindings, cohorts, enumerate_budget, project, stream
from experiments.witness.flow import (Edge, Receipt, audit, compile_rule, hard_world,
                                      marginal, mincut, receipt, split_paths)
from experiments.witness.frontier import paths, population, run
from experiments.witness.repair import Repair, ambiguity_capsules
from experiments.witness.study import exact_case, risk, sample_case, world


class WitnessTests(unittest.TestCase):
    def test_minimum_cuts_against_enumeration(self):
        rng = Random(32)
        for n in range(2, 7):
            for _ in range(8):
                cap = {Edge(a, b, str(label)): rng.randint(0, 9)
                       for a in range(n) for b in range(a+1, n) for label in range(2)}
                side, used = mincut(cap, 0, n-1)
                def cut(s):
                    return sum(c for e, c in cap.items() if e.u in s and e.v not in s)
                best = min(cut({0} | {k+1 for k, b in enumerate(mask) if b})
                           for mask in product((0, 1), repeat=n-2))
                self.assertEqual(best, cut(side))
                self.assertEqual(best, sum(c for e, c in used.items() if e.u == 0))

    def test_adversary_reproduces_every_marginal(self):
        for n in (2, 4, 7):
            for flow in (world(n), population(n)):
                cut = compile_rule(flow)
                completion = hard_world(flow, cut)
                self.assertEqual(risk(completion, cut), cut.bound)
                for b, law in enumerate(completion):
                    observed = Counter()
                    for p, weight in law:
                        self.assertEqual(p[0].u, 0)
                        self.assertEqual(p[-1].v, 1)
                        for e in p:
                            observed[e] += weight
                    self.assertEqual(observed, Counter({e: ab[b] for e, ab in flow.items()}))
                once = compile_rule(flow, exact=True)
                with self.assertRaises(ValueError):
                    hard_world(flow, once)
                self.assertGreaterEqual(once.bound, cut.bound)
                self.assertEqual(once.bound, risk(completion, once))

    def test_exact_measurability_and_repair(self):
        obs = population(4)
        learned = compile_rule(obs)
        repair = Repair(obs, learned)
        self.assertEqual(len(repair.split), 3)
        for capsule in repair.challenges.values():
            a, b = ambiguity_capsules(capsule)
            self.assertEqual(Counter(a[0]+a[1]), Counter(b[0]+b[1]))
            self.assertNotEqual(sum(map(learned.decide, a)), sum(map(learned.decide, b)))
        paths4 = [p for _, p in paths(4)]
        for p in paths4:
            self.assertEqual(sum(repair.contributions(p)), learned.decide(p))
        # Even nonoptimal cuts and different bit values must be repairable.
        rng = Random(41)
        for _ in range(20):
            rule = compile_rule({e: (rng.randrange(6), rng.randrange(6)) for e in obs})
            logger = Repair(obs, rule)
            for p in paths4:
                self.assertEqual(sum(logger.contributions(p)), rule.decide(p))

    def test_asymptotic_and_clocked_prices(self):
        for n in (2, 4, 8, 16):
            row = exact_case(n)
            self.assertGreater(row["ratio"], n*.8)
        case = run(5)
        self.assertEqual(case["all_paths"], 242)
        self.assertEqual(case["split_vertices"], 4)

    def test_sampling_limits(self):
        path = (Edge(0, 1, "blue"),)
        log = receipt(path, 1, 0, Random(17))
        self.assertEqual(log.vote, 0)
        rule = compile_rule(marginal([log]))
        self.assertEqual(rule.decide(path), 0)
        self.assertLess(audit(rule, [log]*200, 1), .1)
        with self.assertRaises(ValueError):
            audit(rule, [Receipt(log.edge, 2, 0)], 1)
        with self.assertRaises(ValueError):
            split_paths({Edge(0, 2): 1})
        row = sample_case(n=4, jobs=2000)
        self.assertLess(row["audit_upper_95"], .5)

    def test_unseen_values_and_field_projection(self):
        def proposals(left, right):
            return [(1, "objects", {"ref": left, "parts": [{"f": "mid"}]}),
                    (2, "objects", {"ref": right, "parts": [{"f": "other"}]}),
                    (3, "variants", {"name": "mid", "variants": {"123": {"sku": "query"}}})]
        train = bindings.arcs(proposals("x", "y"))
        schema = {k: i+2 for i, k in enumerate(sorted({k for k, _, _ in train}))}
        def graph(a, b, keep=None):
            return bindings.graph_of(bindings.arcs(proposals(a, b)), schema, keep)[0]
        evidence = bindings.evidence(graph("x", "y"), ("query",), ("y", "x"), 3)
        edges = bindings.trace(evidence)
        bank = [Receipt(e, 3, 1) for e in edges]
        rule = bindings.fit(bank)
        keep = bindings.selected(rule)
        row = bindings.Example(0, 1, set(), ("query",), ("b", "a"), 1, False)
        self.assertEqual(bindings.predict(rule, graph("a", "b", keep), row, 3), 1)
        row.ids = ("a", "b")
        self.assertEqual(bindings.predict(rule, graph("a", "b", keep), row, 3), 0)

    def test_repaired_logs_distinguish_old_twins(self):
        result = cohorts.run(jobs=4000)
        self.assertTrue(result["old_identical"])
        self.assertFalse(result["new_identical"])
        self.assertEqual(result["split_nodes"], 1)
        for i, row in enumerate(result["outcomes"]):
            self.assertAlmostEqual(row["true_accuracy"], (11-i)/12)
            self.assertAlmostEqual(row["one_crossing"], .75)
            self.assertLess(row["old_accuracy_lower95"], row["true_accuracy"])
            self.assertLess(abs(row["next_accuracy"] - row["true_accuracy"]), 4*row["next_se"])

    def test_budget_without_assumed_optimal_cuts(self):
        rows = enumerate_budget.run()["budgets"]
        self.assertEqual([r["refinements_exactly_k"] for r in rows], [1, 5, 24])
        self.assertEqual([r["best_contrast_exactly_k"] for r in rows], [1, 2, 3])

    def test_deployed_program_roundtrip_and_fallback(self):
        observations = [
            (1, "get_order_details", {"order_id": "first", "items": [{"id": "match"}]}),
            (2, "get_order_details", {"order_id": "second", "items": [{"id": "other"}]}),
        ]
        facts = bindings.arcs(observations)
        schema = {k: i+2 for i, k in enumerate(sorted({k for k, _, _ in facts}))}
        graph = bindings.graph_of(facts, schema)[0]
        opts = ("second", "first")
        path = bindings.trace(bindings.evidence(graph, ("match",), opts, 3))
        for mode in ("learn", "nearest", "clock", "single"):
            policy = stream.learn([Receipt(e, 3, 1) for e in path], mode)
            code = stream.program(policy, schema, mode)
            buf, peak = stream.replay(code, iter(observations), 512)
            self.assertLessEqual(peak, 512)
            self.assertEqual(stream.answer(buf, ("match",)), "first")
            short, _ = stream.replay(code, iter(observations), 32)
            self.assertEqual(stream.answer(short, ("match",)), "second")

    def test_signatures_and_opposing_credit(self):
        # Two initially interchangeable paths. One extra receipt breaks the tie.
        token = '[[[2],1],[[3],1]]'
        observed = Edge(0, 1, token)
        bank = [Receipt(observed, 1, 1)]
        original = compile_rule({observed: (0, 2), bindings.flip(observed): (2, 0)})
        reduced, fields, labels = project.project(original, bank, lambda p: 0)
        self.assertEqual(fields, {2})
        self.assertTrue(project.alias_test({2, 3}, fields, labels, ['[[[3],1]]']))
        self.assertFalse(project.alias_test({2, 3}, fields, labels, [token]))
        self.assertEqual(reduced.decide([Edge(0, 1, '[[[2],1]]')]), 1)

        # Field 3 can be dropped even though the signatures then collide.
        blank = Edge(0, 1, '[]')
        extra = Edge(0, 1, '[[[3],1]]')
        flow = {blank: (3, 0), observed: (0, 5), extra: (3, 0)}
        rule, keep = project.minimal(flow, lambda p: 0)
        self.assertEqual(keep, {2})
        self.assertEqual(rule.bound, 0)
        self.assertEqual(compile_rule(project.coarsen(flow, {3})).bound, 3)
        flow[extra] = (1, 2)
        flow[observed] = (1, 3)
        rule, keep = project.minimal(flow, lambda p: 0)
        self.assertEqual(keep, {3})
        self.assertEqual(rule.bound, 2)

    def test_synthesized_field_tests_against_union_search(self):
        rng = Random(413)
        for _ in range(32):
            # Either time may be the optimal cut. The two-word events
            # also check that preserving half a path does not count.
            flow = {Edge(u, v, event): (rng.randrange(7), rng.randrange(7))
                    for u, v in ((0, 2), (2, 1))
                    for event in ("[]", "[[[2,3],1]]", "[[[4],1]]",
                                  "[[[2,3],1],[[4],1]]", "[[[2,-5],0]]")}
            a, ids_a = project.minimal(flow, bindings.rule_bytes)
            b, ids_b = project.unions(flow, bindings.rule_bytes)
            self.assertEqual(ids_a, ids_b)
            self.assertEqual(a.bound, b.bound)
            self.assertEqual(a.bound, compile_rule(flow).bound)

    def test_width_independent_lp(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("optional numerical check requires scipy")
        from experiments.witness.check_lp import run as solve
        from experiments.witness import mrc
        for row in mrc.run():
            self.assertLess(row["gap"], 1e-9)
        result = solve()
        self.assertEqual(result["world_count"], 25)
        for row in result["results"]:
            gain = min(F(1, 4) + F(row["w"]), F(1, 3))
            self.assertAlmostEqual(row["worst_gain"], float(gain))
            self.assertLess(row["max_residual"], 1e-9)
