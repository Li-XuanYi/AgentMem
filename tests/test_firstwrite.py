import json
import os
from pathlib import Path
import unittest

from experiments.latebind.firstwrite import aligned, run


RESULT = Path(__file__).parents[1]/"experiments"/"latebind"/"firstwrite.json"


class FirstWriteTests(unittest.TestCase):
    def test_ignore_replayed_turns(self):
        trace = {"transcript": "[memory shown]\n[user] history\n[tool refund] old"
                 "\n[user] check\n[tool get_order] now\n[user] wait\n[tool send_message] now",
                 "tool_calls": [{"name": "get_order"}, {"name": "send_message"}]}
        turns = list(aligned(trace, ["check", "wait"]))
        self.assertEqual([x[2][0]["name"] for x in turns], ["get_order", "send_message"])
        with self.assertRaises(ValueError):
            list(aligned(trace, ["wrong", "wait"]))
        with self.assertRaises(ValueError):
            list(aligned(trace, ["wait"]))

    def test_first_write_vs_rejection(self):
        data = json.loads(RESULT.read_text("utf8"))
        for domain in data.values():
            self.assertEqual(sum(x["holds"] for x in domain["conditions"].values()), 720)
        pairs = data["D1"]["pairs"]
        self.assertEqual(len(pairs), 8)
        self.assertEqual(len({r["arc"] for r in pairs}), 6)
        self.assertEqual(sum(r["earlier_passed"] for r in pairs), 7)
        self.assertEqual(sum(r["later_attempt"] for r in pairs), 7)
        self.assertEqual(sum(r["replay"]["hold"] == "correct" for r in pairs), 6)
        self.assertEqual(sum(r["replay"]["hold_and_correct"] == "correct" for r in pairs), 7)
        absent, = [r for r in pairs if not r["later_attempt"]]
        self.assertEqual(absent["later_reads"], ["refunded"])
        self.assertEqual(absent["replay"]["hold_read"], "delivered")
        c4 = [r for r in pairs if r["condition"] == "C4"]
        self.assertEqual(len(c4), 4)
        self.assertTrue(all(r["pending_field"] for r in c4))
        self.assertEqual(sum(r["processed_field"] for r in c4), 1)
        self.assertEqual(sum(r["amount_correct"] for r in c4), 3)

    @unittest.skipUnless(os.environ.get("AGENTMEM_MERIT"), "optional MERIT logs absent")
    def test_merit_reproduction(self):
        actual = run(Path(os.environ["AGENTMEM_MERIT"]))
        self.assertEqual(actual, json.loads(RESULT.read_text("utf8")))
