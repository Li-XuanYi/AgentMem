import json
import os
import unittest
from itertools import combinations, product
from pathlib import Path

from experiments.afterwrite.decision import enroll, identify, read_tables, run as evaluate_decision
from experiments.afterwrite.learner import induce
from experiments.afterwrite.planner import compile_test, execute, extend, packing, splits
from experiments.afterwrite.study import population, run, table


def union():
    return induce(lambda word: int(1 in word))


class AfterWriteTest(unittest.TestCase):
    def test_induce(self):
        for flag in range(3):
            for name, score in [
                ("first", lambda w: bool(w) and w[0] == flag),
                ("last", lambda w: bool(w) and w[-1] == flag),
                ("any", lambda w: flag in w),
            ]:
                m = induce(score)
                self.assertEqual(len(m.states), 3 if name == "first" else 2)
                for w in product(range(3), repeat=6):
                    mask = m.answer(m.stream(3, w))
                    self.assertEqual(bool(mask & (1 << flag)), bool(score(w)))

    def test_unknown_dynamics(self):
        with self.assertRaises(ValueError):
            induce(lambda w: False)
        with self.assertRaises(ValueError):
            induce(lambda w: bool(w) and w[-1] == 1 and 2 not in w)
        # No finite training horizon guarantees unrestricted identification.
        score = lambda w: 1 in w and len(w) < 10
        learned = induce(score)
        self.assertTrue(learned.answer(learned.stream(3, [1]*10)))
        self.assertFalse(score((1,)*10))

    def test_all_intersections(self):
        m = union()
        n = 4
        full = (1 << n)-1
        for bank in combinations(range(1, full+1), 3):
            words = [tuple(i for i in range(n) if p & (1 << i)) for p in bank]
            columns = table(m, n, words)
            for k in (1, 2, 3):
                for q in splits(n):
                    feasible = False
                    for indices in combinations(bank, k):
                        both = full
                        for p in indices:
                            both &= p
                        feasible |= (q & both) in (0, both)
                    plan = compile_test(columns, n, q, k)
                    self.assertEqual(plan is not None, feasible)
                    if plan is None:
                        continue
                    for x in range(n):
                        used = set()

                        def grade(i, w):
                            self.assertNotIn(i, used)
                            used.add(i)
                            return int(x in words[i] or x in w)
                        self.assertEqual(execute(plan, grade), int(bool(q & (1 << x))))
                        self.assertLessEqual(len(used), k)

    def test_discovery(self):
        self.assertEqual(population(6), {27: 435, 31: 20})
        trace, retained = extend(union(), 6, [], combinations(range(6), 2))
        self.assertEqual(len(retained), 3)
        self.assertEqual(len(trace), 3)
        tables = table(union(), 6, [(0, 1), (2, 3), (4, 5)])
        self.assertIsNone(packing(tables, 6)[0])
        for q in splits(6):
            self.assertIsNotNone(compile_test(tables, 6, q, 2))

    def test_better_baseline_and_strict_scorer(self):
        fresh, _ = packing(table(union(), 6, [()]), 6)
        self.assertEqual(fresh, (0,))
        strict = induce(lambda w: w == (2,))
        saturated = table(strict, 6, [(0, 1), (1, 2), (0, 2)])
        self.assertTrue(all(compile_test(saturated, 6, q, 2) is None for q in splits(6)))

    def test_final_decision(self):
        machine = union()
        for bank, best in [([(0, 1), (1, 2), (2, 0)], 2),
                           ([(2, 0), (0, 3), (2, 4)], 1),
                           ([(0, 1), (2, 3), (4, 5)], 3)]:
            checkpoint = enroll(machine, 6, bank)
            tables = read_tables(machine, 6, checkpoint)
            words, decoder = identify(tables, 6)
            self.assertEqual(sum(map(len, words)), best)
            for x in range(6):
                actual = tuple(int(x in p+w) for p, w in zip(bank, words))
                self.assertEqual(decoder[actual], x)
            self.assertIsNone(identify(tables[:2], 6))

    def test_odd_cycle_witness(self):
        for n in (3, 5, 7, 9):
            edges = [(i, (i+1) % n) for i in range(n)]
            for e in range(n):
                side = {(e+1+2*i) % n for i in range((n+1)//2)}
                self.assertEqual([j for j, (a, b) in enumerate(edges)
                                  if (a in side) == (b in side)], [e])

    @unittest.skipUnless(os.environ.get("AGENTMEM_MERIT")
                         and (Path(os.environ["AGENTMEM_MERIT"])/"merit"/"metrics.py").exists(),
                         "pinned MERIT including metrics.py not supplied")
    def test_reproduction(self):
        actual = run(Path(os.environ["AGENTMEM_MERIT"]))
        path = Path(__file__).parents[1]/"experiments"/"afterwrite"/"results.json"
        self.assertEqual(json.loads(json.dumps(actual)), json.loads(path.read_text("utf8")))
        control = evaluate_decision(Path(os.environ["AGENTMEM_MERIT"]))
        self.assertEqual(json.loads(json.dumps(control)),
                         json.loads(path.with_name("decision.json").read_text("utf8")))
