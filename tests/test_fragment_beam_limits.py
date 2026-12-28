"""Synthetic BEAM checks. No benchmark cache or labels are required."""
from functools import lru_cache
from itertools import product
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("BEAM cut diagnostics require numpy")

from experiments.fragment_index import beam_limits as bl


class BeamLimitsTest(unittest.TestCase):
    def setUp(self):
        # Four high distractors. The final message loses a tie against message 0.
        self.rows = [
            ([3, 1], [4, 5], [5]),       # always
            ([3, 1], [0, 1], [5]),       # impossible even at a tie
            ([3, 1], [0, 2], [5]),       # both sides required
            ([3, 1], [0, 4], [5]),       # promote
            ([3, 1], [2, 3], [5]),       # suppress
            ([3, 1], [2, 4], [5]),       # either
            ([1, 3], [4, 2], [5]),       # half succeeds, W3 fails
            ([3, 1], [4, 5], list(range(6))),
            ([3, 1], [0, 2], None),
        ]
        self.item = dict(docs=[["x"]] * 6, queries=[str(i) for i in range(len(self.rows))],
                         evidence=[g for _, _, g in self.rows])
        self.models = {m: ([1, 2] if m == "w3_fixed" else [1.0] + [0.] * 5)
                       for m in bl.WRITERS if m != "half"}
        self.tables = [[a, *([[9]] * 4), b] for a, b, _ in self.rows]
        self.arrays = [np.array(cols) for cols in zip(*self.tables)]
        self.features = [np.zeros((a.shape[1], 6)) for a in self.arrays]
        for x in self.features:
            x[:, 0] = np.arange(len(x))
        cuts = {m: int(m not in ("half", "w3_fixed")) for m in bl.WRITERS}
        self.ranks = [{m: self.rank(table, cut, cut) for m, cut in cuts.items()}
                      for table in self.tables]

    @staticmethod
    def rank(table, left, right):
        scores = [table[0][left], 9, 9, 9, 9, table[-1][right]]
        return sorted(range(6), key=lambda i: -scores[i])[:5]

    def test_replay_and_exhaustive_bounds(self):
        with patch.object(bl.index, "alternatives", return_value=(self.features, self.arrays)) as alt:
            out = bl.replay([self.item] * 2, [self.ranks] * 2, self.models, None)
        self.assertEqual(alt.call_count, 2)
        self.assertEqual((out["total"], out["replayed"]), (18, 144))
        for name, n, failures in (("all", 16, 4), ("at_most_five", 14, 2)):
            group = out[name]
            self.assertEqual((group["n"], group["all_choices_succeed"],
                              group["all_choices_fail"], group["variable"]), (n, 2, failures, 10))
            for method, base in (("half", 0), ("w3", 1)):
                edits = {}
                for table, gold in zip(self.tables, self.item["evidence"]):
                    if gold is None or (name != "all" and len(gold) > 5):
                        continue
                    costs = [(i != base) + (j != base) for i, j in product(range(2), repeat=2)
                             if set(gold) <= set(self.rank(table, i, j))]
                    key = str(min(costs)) if costs else "impossible"
                    edits[key] = edits.get(key, 0) + 2
                self.assertEqual(group["min_edits"][method], edits)
            self.assertEqual(group["repairs_by_side"]["half"],
                             dict(promote=2, suppress=2, either=2, need_both=2))
            self.assertEqual(group["repairs_by_side"]["w3"],
                             dict(promote=0, suppress=0, either=2, need_both=0))

    def test_unmapped_question_still_checked(self):
        self.ranks[-1]["w3_shuffle"].reverse()
        with patch.object(bl.index, "alternatives", return_value=(self.features, self.arrays)):
            with self.assertRaisesRegex(ValueError, "top five differ for w3_shuffle"):
                bl.replay([self.item], [self.ranks], self.models, None)

    def test_against_serialized_indices(self):
        rng = np.random.default_rng(42)

        @lru_cache(None)
        def lookup(text):
            return bl.index.unit(rng.normal(size=384).astype(np.float32))

        docs = [[" ".join(f"t{i}v{j}" for j in range(n))]
                for i, n in enumerate([8, 64, 128, 129, 199, 301, 385])]
        item = dict(docs=docs, queries=["t3v3", "t2v7 t5v8"], evidence=[[3], [2, 5]])
        self.models["w3_fixed"] = [3, 4]
        packed = [bl.index.encode_document(doc, lookup, self.models) for doc in docs]
        ranks = []
        for query in item["queries"]:
            terms = sorted(bl.index.words(query))
            ranks.append({m: bl.top5(bl.index.lookup_scores([p[m] for p in packed],
                                                            lookup(query), terms)["mixed"])
                          for m in bl.WRITERS})
        out = bl.replay([item], [ranks], self.models, lookup)
        self.assertEqual(out["replayed"], 16)
