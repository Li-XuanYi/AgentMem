"""Synthetic checks for deployment and action labels."""
from itertools import combinations
import unittest
try:
    import numpy as np
    import scipy
    from rank_bm25 import BM25Okapi
except ImportError:
    raise unittest.SkipTest("requires numpy, scipy and rank-bm25")

from experiments.delivery_credit import actions, inputs, pool, receipt, run


class Tables(unittest.TestCase):
    def test_all_moves_against_prefixes(self):
        for n in range(1, 8):
            costs = np.array([1025, 3, 4096, 76, 1000, 1024, 9876][:n])
            for size in range(1, n+1):
                for g in combinations(range(n), size):
                    marker, _ = receipt.observe(n, g)
                    rank, table = actions.responses(n, marker, costs)
                    for j, (a, b) in enumerate(actions.layout(n)[0]):
                        move = [int(i) for i in (a, b) if i<n]
                        order = move + [i for i in range(n) if i not in move]
                        last = max(order.index(k) for k in g)+1
                        self.assertEqual(rank[j], last)
                        self.assertEqual(receipt.finish(n, marker, move), last)
                        length = sum(costs[k] for k in order[:last])-1
                        self.assertEqual(table[j].tolist(), [last<=5 and length<=b for b in actions.CAPS])
            self.assertFalse(actions.responses(n, [-1], costs)[1].any())

    def test_offline_fit_and_no_feedback_deployment(self):
        rng = np.random.default_rng(44)
        groups = np.arange(7)//2
        records = []
        for g in ([-1], [6], [0, 1], [5, 6], [0, 1, 3, 4], [1, 3, 4, 5, 6]):
            x = rng.normal(size=(7, 4))
            costs = rng.integers(1, 2000, size=7)
            records.append(((x, groups, x@x.T, costs), g))
        models, diagnostics = actions.fit(records)
        info = diagnostics["totals"]
        self.assertEqual(info["calls"], info["direct_calls"])
        self.assertEqual(info["tail_exact"], 3)
        self.assertEqual(diagnostics["opportunity"]["questions"], 6)
        self.assertGreaterEqual(diagnostics["opportunity"]["top5_both_needed"], 1)
        for x, _ in records:
            top = actions.predict(models, *x[:3])
            self.assertEqual(set(top), set(actions.METHODS))
            for pred in top.values():
                self.assertEqual(len(set(pred)), 5)
        zeros = {k:np.zeros_like(w) for k,w in models.items()}
        for pred in actions.predict(zeros, *records[0][0][:3]).values():
            self.assertEqual(pred.tolist(), list(range(5)))

    def test_bm25_pool_and_cross_permutation(self):
        docs = [["red", "red and grey", "black"], ["blue", "rose", "red x y", "blue blue"]]
        group = inputs.make_packet(docs, ["blue"])
        rng = np.random.default_rng(7)
        vectors = {s:rng.normal(size=384).astype(np.float32) for s in group["docs"]}
        def lookup(s):
            return vectors[s]
        row = next(pool.channels(group, lookup))
        ref = BM25Okapi([s.split(" ") for s in group["docs"]]).get_scores(["blue"])
        self.assertEqual(np.argsort(ref)[::-1][:5].tolist(), row["ref"]["bm25"])
        for order in row["ref"].values():
            self.assertEqual(len(set(order)), 5)
        ids, (x, groups, sim, costs) = run.features(group, row, np.arange(7), lookup)
        self.assertEqual(ids.tolist(), row["pool"][::-1])
        self.assertEqual(costs.tolist(), row["costs"][::-1])
        self.assertEqual(groups.tolist(), [int(i>=3) for i in ids])
        self.assertTrue(np.allclose(sim, sim.T))
        self.assertTrue(np.allclose(x.mean(axis=0), 0))
        self.assertEqual(run.labels(ids, [int(ids[0]), 77]), [-1, 0])
        self.assertEqual(len(run.GRID), 66)
        self.assertEqual(pool.window(6, 7), [2, 3, 4, 5, 6])

    def test_two_outside_can_only_be_rescued_jointly(self):
        rank, table = actions.responses(8, [7,6], np.ones(8, int))
        tally = actions.opportunity(rank, table, 8)
        self.assertEqual(tally["top5_both_needed"], 1)
        self.assertFalse(table[:9].any())
        self.assertTrue(table[9:].any())
