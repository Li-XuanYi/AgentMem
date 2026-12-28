import json
import unittest

from experiments.loops.learn import fit


def pair(seed=1, verb="goto", masks=(1, 0), successes=(1, 0),
         rewards=(1.0, 0.0, 0.5, 0.5), clean=True):
    row = dict(seed=seed, verb=verb, clean=clean)
    arms = ("active_skip", "sham_skip", "active_keep", "sham_keep")
    for key, mask, success, reward in zip(
        arms, masks * 2, successes + (1, 1), rewards, strict=True
    ):
        row[key] = dict(mask=mask, success=success, reward=reward, steps=1)
    return row


class TestLearn(unittest.TestCase):
    def test_empty_and_json(self):
        result = fit([])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result["models"]["hand"], dict(goto=1, pickup=2, open=4))
        for method, model in result["models"].items():
            self.assertEqual(result["costs"][method]["steps"], 0)
            if method != "hand":
                self.assertEqual(model, dict(goto=0, pickup=0, open=0))

    def test_signed_difference_and_shared_bit(self):
        rows = [pair(masks=(9, 8)), pair(2, "open", (8, 12), (0, 1)),
                pair(3, "pickup", (8, 2))]
        result = fit(iter(rows))
        models = result["models"]
        self.assertEqual(models["paired"], dict(goto=1, pickup=8, open=4))
        self.assertEqual(models["independent"], models["paired"])
        self.assertEqual(models["single"], dict(goto=0, pickup=8, open=0))
        self.assertEqual(result["losses"]["paired"]["pickup"],
                         {"0": 1, "1": 1, "2": 2, "4": 1, "8": 0})
        self.assertEqual(result["costs"]["single"]["steps"], 3)
        self.assertEqual(result["costs"]["independent"]["steps"], 6)

    def test_distinct_objectives(self):
        row = pair(masks=(9, 8), successes=(1, 1), rewards=(1, 0.1, 0.4, 0.9))
        result = fit([row])
        self.assertEqual(result["models"]["paired"]["goto"], 0)
        self.assertEqual(result["models"]["independent"]["goto"], 8)
        self.assertEqual(result["models"]["direct"]["goto"], 1)
        self.assertAlmostEqual(result["losses"]["direct"]["goto"]["1"], -1.9)

    def test_tied_best_nonzero_rules_abstain(self):
        for method, model in fit([pair(masks=(3, 0))] * 2)["models"].items():
            if method != "hand":
                self.assertEqual(model["goto"], 0)
        for gap, expected in [(5e-13, 0), (2e-12, 1)]:
            row = pair(masks=(1, 2), rewards=(0.5 + gap, 0.5, 0, 0))
            self.assertEqual(fit([row])["models"]["direct"]["goto"], expected)

    def test_budget_includes_dirty_pairs_and_stops_on_first_overrun(self):
        rows = [pair(4), pair(2, "pickup", (2, 0)), pair(3),
                pair(1, "open", (4, 0), clean=False)]
        result = fit(rows)
        self.assertEqual(result["costs"]["paired"]["steps"], 8)
        self.assertEqual(result["costs"]["direct"]["steps"], 16)
        self.assertEqual(result["costs"]["direct_budget"], dict(
            steps=8, pairs=2, clean_pairs=1, clean_by_verb=dict(goto=0, pickup=1, open=0),
        ))
        self.assertEqual(result["models"]["direct_budget"], dict(goto=0, pickup=2, open=0))
        for method, model in result["models"].items():
            if method != "hand":
                self.assertEqual(model["open"], 0)
        rows[1]["sham_keep"]["steps"] += 1
        limited = fit(rows)["costs"]["direct_budget"]
        self.assertEqual((limited["steps"], limited["pairs"], limited["clean_pairs"]), (4, 1, 0))
