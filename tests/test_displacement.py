import json
import os
from pathlib import Path
import unittest

from experiments.displacement import bound, witness
from experiments.displacement.discover import Bank, infer
from experiments.displacement.study import run, test_set as separate


RESULT = Path(__file__).parents[1]/"experiments"/"displacement"/"results.json"


class DisplacementTests(unittest.TestCase):
    def test_order(self):
        self.assertEqual([bound.threshold(q, 3) for q in [(2, 3, 3), (3, 2, 3)]], [1, 2])
        self.assertEqual([bound.forward(q, 3) for q in [(2, 3, 3), (3, 2, 3)]], [2, 2])
        self.assertEqual(bound.threshold([], 1), 0)
        self.assertEqual(bound.forward([2, 3, 5], 30), 0)
        for dims in ((), (2,), (3, 2), (2, 3, 2), (2,)*5):
            for states in (1, 2, 3):
                self.assertEqual(bound.brute(dims, states), bound.threshold(dims, states))
                menus, costs = bound.compile_code(dims, states)
                self.assertEqual(costs[0], bound.threshold(dims, states))
                self.assertEqual(len(menus), len(dims))
        with self.assertRaises(ValueError):
            bound.threshold([1], 3)

    def test_witness(self):
        self.assertEqual(witness.audit(), json.loads(RESULT.read_text("utf8"))["witness"])
        with self.assertRaises(ValueError):
            witness.find((2,), 2, witness.oracle((2,), 2))
        # Nonmonotonic replay. The returned adjacent pair must still straddle.
        def read(s):
            return [int(len(s) in (1, 3, 4)), 0, 0, 0, 0]
        j, context, probes = witness.locate(5, read, [1, 2, 3, 4], 0, 1)
        self.assertEqual((read(context)[0], read(set(context) | {j})[0]), (0, 1))
        self.assertLessEqual(probes, 2)

    def test_generate(self):
        samples = [([f"alpha id{i} p{i}", f"beta id{i} z{i}"], f"emit id{i} now",
                    "u", {"ref": f"id{i}", "value": f"z{i}"}) for i in range(5)]
        (p, _), = infer(samples)
        self.assertEqual(separate(["010", "111", "000"]), [0, 1])
        self.assertEqual(separate(["010", "111", "010"]), [0])
        for compact in (False, True):
            for rival, value in [(False, "z7"), (True, "p7")]:
                b = Bank(p, compact=compact, rival=rival)
                for text in ["alpha id7 p7", "beta id7 z7", "alpha id8 p8", "beta id8 z8"]:
                    self.assertIsNone(b.step(text))
                self.assertIsNone(b.step("emit id7 never"))
                self.assertEqual(b.step("emit id7 now"), ("u", {"ref": "id7", "value": value}))
                self.assertLessEqual(b.peak, b.cap)
        with self.assertRaises(ValueError):
            Bank(p, 1).step("other")

    def test_logged_controls(self):
        results = json.loads(RESULT.read_text("utf8"))
        for d in ("d1", "d2", "d3"):
            r = results[d]
            self.assertEqual(r["holdout"]["total"]["clean"], 40)
            self.assertEqual(r["holdout"]["total"]["rival"], 0)
            self.assertEqual(r["wording"]["invariant"]["today"], 0)
            for label in ("heldout", "seen"):
                raw = r["replay"][label]["raw"]
                self.assertEqual(raw["mismatch_pre"] + raw["mismatch_score"], 0)
            self.assertLessEqual(r["packed"]["10"]["peak"], 512)
        c4 = results["d1"]["replay"]["heldout_C4"]
        self.assertEqual([c4[m]["early_now_earned"] for m in ("gate", "replace")], [3, 4])
        for row in results["sqlite"]:
            self.assertEqual(row["worst"], row["reverse"])
            self.assertEqual(row["exact"], 256)
            self.assertEqual(row["late_alone_adaptive"], row["states"])

    @unittest.skipUnless(os.environ.get("AGENTMEM_MERIT"), "optional MERIT logs absent")
    def test_release(self):
        real = json.loads(json.dumps(run(Path(os.environ["AGENTMEM_MERIT"]))))
        self.assertEqual(real, json.loads(RESULT.read_text("utf8")))
