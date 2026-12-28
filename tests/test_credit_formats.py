import json
import unittest

from experiments.credit_tests.readout_audit import answer, audit_rows
from experiments.credit_tests.reparse import decode_table


class CodebookTest(unittest.TestCase):
    table = ("F1/A,F2/A -> STEP-00\nF1/A,F2/B -> STEP-01\n"
             "F1/B,F2/A -> STEP-02\nF1/B,F2/B -> STEP-03 Extra comment.\n")
    book = ("Authoritative signal lexicon for ledger TEST: F1/A means cap=open; "
            "F1/B means cap=closed; F2/A means lid=up; F2/B means lid=down.\n")
    signals = "TEST F1/B. Current signed signal.\nTEST F2/A. Current signed signal."
    probe = {"state_legend": json.dumps({"cap": ["open", "closed"], "lid": ["up", "down"]}),
             "action_choices": ["STEP-00", "STEP-01", "STEP-02", "STEP-03"]}

    def test_multi_condition_edges_and_last_row(self):
        self.assertEqual(audit_rows(self.table), (4, 4, 4, 4))
        _, rows = decode_table({4: self.table})
        self.assertEqual(rows[-1], (("F1/B", "F2/B"), "STEP-03"))

    def test_book_and_evidence_required(self):
        full = self.table + self.book + self.signals
        self.assertEqual(answer(full, self.probe)["output"]["action"], "STEP-02")
        for missing in [self.table, self.book, self.signals.splitlines()[1]]:
            self.assertEqual(answer(full.replace(missing, ""), self.probe)["output"]["decision"],
                             "abstain")
        self.assertIsNone(answer(full.replace("TEST F2", "OTHER F2"), self.probe)["output"]["action"])
