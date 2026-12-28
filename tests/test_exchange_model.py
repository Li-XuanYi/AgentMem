"""Constructed histories only. Do not require any downloaded assets."""
from itertools import combinations
import unittest

try:
    import numpy as np
    from experiments.exchange import audit, design, model, native
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy"}:
        raise
    raise unittest.SkipTest(f"Exchange studies require {exc.name}") from exc


class PolicyTests(unittest.TestCase):
    def test_actions_match_literal_swaps(self):
        order = np.arange(11, -1, -1)
        for count in (1, 2, 4):
            for g in combinations(range(13), count):
                before, required, table = audit.action_table(order, g)
                self.assertEqual(before, set(g).issubset(order[:5]))
                for i in range(2):
                    self.assertEqual(required[i], order[3+i] in g)
                    for j in range(7):
                        chosen = list(order[:5])
                        chosen[3+i] = order[5+j]
                        self.assertEqual(table[i,j], set(g).issubset(chosen))

    def test_rejected_hit_wrong_slot_and_avoidable_harm(self):
        def entry(gain):
            table = np.full((2,7), -10.)
            table[0,0] = gain
            return dict(ids=list(range(12)), scores={"j1": table, "j2": table})
        stats = audit.inspect([entry(-1),entry(1),entry(1),entry(1)],
                              {0:[5], 1:[3,5], 2:[3], 3:[3,4]})
        v = stats["methods"]["j1"]
        self.assertEqual(v["fix_rejected"], 1)
        self.assertEqual(v["wrong_eviction"], 1)
        self.assertEqual(v["lost"], 2)
        self.assertEqual(v["both_lost"], 1)
        self.assertEqual(v["avoidable_loss"], 1)

    def test_predict_does_not_need_targets(self):
        rng = np.random.default_rng(17)
        n, r = 8, len(design.KEEP)
        d = dict(x=rng.normal(size=(n,r,8,17)), base=rng.normal(size=(n,r,8)),
                 context=rng.normal(size=(n,r,6)))
        y, all_win, point = zip(*(design.targets([i]) for i in range(n)))
        params, stats = model.train(dict(d, y=np.stack(y), all_win=np.stack(all_win),
                                          point=np.stack(point)))
        self.assertEqual(set(stats), set(model.FULL))
        scores = model.predict(params, d)
        for name, delta in scores.items():
            self.assertEqual(delta.shape, (n,2,7), name)
            self.assertTrue(np.isfinite(delta).all())
        expected = 2*(d["base"][:, :2, 1:]-d["base"][:, :2, :1])
        np.testing.assert_array_equal(scores["gap"], expected)
        self.assertEqual(len(params["j1"]), len(params["direct"]))

    def test_turn_recall_and_exact_are_distinct(self):
        def partial_ref(evidence, delivered):
            return sum(x in delivered for x in evidence)/len(evidence)
        labels = [f"D1:{i}" for i in range(12)]
        rows = [(labels, [labels[0],labels[5]], {0,5})]
        exact, partial = native.outcomes(np.arange(12)[None,:], rows, partial_ref)
        self.assertEqual(exact.shape, (1,15))
        self.assertEqual(partial[0,0], .5)
        self.assertEqual(exact[0,0], 0)
        self.assertEqual(exact[0,1], 1)
        self.assertEqual(exact[0,8], 1)
