import json
import os
from pathlib import Path
import unittest

from experiments.twins import refunds, stress


def saved(name):
    return json.loads(Path(stress.__file__).with_name(name+".json").read_text("utf8"))


class AdditionalChecks(unittest.TestCase):
    def test_central_shift(self):
        data = stress.changes()
        self.assertEqual(json.loads(json.dumps(data)), saved("stress")["changes"])
        self.assertEqual(len(data), 18)
        for row in data:
            self.assertEqual(row["failed"], [])
            self.assertEqual(row["pair_jobs"], row["triple_jobs"])
            self.assertEqual(row["triple_hits"] > 0, row["shift"] == 0)
            self.assertEqual(row["readout_conflicts"], [3, 0] if row["shift"] else [0, 0])

    def test_ablation(self):
        examples = saved("stress")["costs"]
        self.assertEqual(len(examples), 16)
        for e in examples:
            if e["seed"] == 29900:
                row = stress.run(e["name"], e["seed"], False)
                self.assertEqual(row["tasks"], e["direct"])
                self.assertTrue(row["correct"])

    def test_refunds(self):
        info = saved("refunds")
        stats = info["totals"]
        self.assertEqual((info["arcs"], stats["cases"]), (30, 60))
        self.assertEqual(stats["same_after_payment"], 60)
        self.assertEqual(stats["only_status_changes"], 60)
        self.assertEqual(stats["price_is_latest"], 0)
        ex = info["example"]
        self.assertEqual(ex["C0"]["after"], [["read", "delivered", 6000]])
        self.assertEqual(ex["C4"]["after"], [["refund", 1639, True]])
        self.assertEqual(ex["C5"]["before"], ex["C4"]["after"])
        self.assertEqual(ex["C5"]["after"], [["read", "refunded", 6000]])

    @unittest.skipUnless(os.environ.get("AGENTMEM_MERIT"), "optional MERIT logs absent")
    def test_full_audit(self):
        self.assertEqual(refunds.run(Path(os.environ["AGENTMEM_MERIT"])), saved("refunds"))
