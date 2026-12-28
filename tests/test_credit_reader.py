"""Invented public-probe shapes only. No dataset or scorer access."""

import json
import unittest

from experiments.credit_tests.catch_reader import answer


PROBE = {
    "state_legend": json.dumps({
        "door": {"a": "the hatch is open", "b": "the hatch is closed"},
        "permit": {"c": "the pass is valid", "d": "the pass is revoked"},
    }),
    "action_choices": ["go", "wait", "call", "stop"],
    "question": "Can we proceed?",
    "output_contract": "{}",
}
TABLE = """the pass is valid; the hatch is open -> go
the hatch is closed; the pass is valid -> wait
the hatch is open; the pass is revoked -> call
the hatch is closed; the pass is revoked -> stop
"""


class CreditReaderTests(unittest.TestCase):
    def test_order_and_mapping(self):
        text = "The hatch is open. The pass is valid."
        for table, action in [(TABLE, "go"), (TABLE.replace("-> go", "-> call"), "call")]:
            output = answer(table + text, PROBE)
            self.assertEqual(set(output), {"action", "state", "decision", "rationale"})
            self.assertEqual(output["decision"], "act")
            self.assertEqual(output["state"], {"door": "a", "permit": "c"})
            self.assertEqual(output["action"], action)

    def test_alias_and_weak_match(self):
        text = ("The hatch is also known as Bluebird.\n"
                "Bluebird was firmly shut. The pass was withdrawn.")
        self.assertEqual(answer(TABLE + text, PROBE)["action"], "stop")

    def test_authority(self):
        text = ("Confirmed: the hatch is closed. The pass is valid.\n"
                "Archived: the hatch is open. Tentative: the pass is revoked.\n"
                "The hatch is open.")
        self.assertEqual(answer(TABLE + text, PROBE)["action"], "wait")

    def test_no_guess(self):
        for evidence in ["", "The pass is valid.", "The hatch is not open.",
                         "The hatch is closed. The hatch is open.",
                         "The hatch is open. Verified: the hatch is not open.",
                         "If the hatch is open, proceed.", "The hatch might be closed."]:
            with self.subTest(evidence=evidence):
                output = answer(TABLE + "The pass is valid.\n" + evidence, PROBE)
                self.assertEqual(output["decision"], "abstain")
                self.assertIsNone(output["action"])
                self.assertIsNone(output["state"]["door"])
                self.assertTrue(output["rationale"])

    def test_table_integrity(self):
        text = "The pass is valid. The hatch is open."
        for table in ["", TABLE, TABLE.replace("-> go", "-> unknown"),
                      TABLE.replace("the hatch is open -> go", "the pass is valid -> go"),
                      TABLE + "the hatch is open; the pass is valid -> stop\n"]:
            with self.subTest(table=table):
                self.assertEqual(answer(table + ("" if table == TABLE else text), PROBE)
                                 ["decision"], "abstain")

    def test_direction(self):
        probe = dict(PROBE, state_legend=json.dumps({"order": {
            "x": "red before green", "y": "green before red"}}))
        text = "red before green -> stop\ngreen before red -> go\ngreen earlier than red"
        self.assertEqual(answer(text, probe)["action"], "go")
