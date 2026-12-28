"""Small, offline checks for the post hoc CATCH analysis."""
from itertools import product
import json
import unittest

from experiments.delivery_credit.catch_check import check_table, classify, predict, summarize


def probe():
    legend = {"gate": {"open": "task gate is open", "closed": "task gate is closed"}}
    return dict(question="Continue task?", state_legend=json.dumps(legend),
                output_contract=json.dumps({"state_schema": {"gate": ["open", "closed"]}}),
                action_choices=["STEP-00", "STEP-01"])


class CatchAudit(unittest.TestCase):
    def test_all_three_item_functions(self):
        for bits in product((False, True), repeat=8):
            successes = [s for s in range(8) if bits[s]]
            minima = [s for s in successes if not any(t != s and t & s == t for t in successes)]
            harms = sum(not bits[s + a] for s in successes for a in (1, 2, 4) if not s & a)
            matches = [g for g in range(1, 8)
                       if [s for s in range(8) if s & g == g] == successes]
            category, count, edges, size = classify(bits)
            self.assertEqual((count, edges), (len(minima), harms))
            self.assertEqual(category == "single_required_set", bool(matches))
            self.assertEqual(size, matches[0].bit_count() if matches else None)
            _, entries, errors = check_table(bits)
            self.assertEqual(entries, 10)
            if matches or not successes:
                self.assertEqual(errors, 0)
            if bits[0]:
                self.assertEqual(errors, entries)

    def test_failures_overlap_categories(self):
        alternative = [bool(m & 3) for m in range(8)]
        self.assertEqual(classify(alternative), ("alternatives", 2, 0, None))
        self.assertGreater(check_table(alternative)[2], 0)
        alternative[-1] = False
        self.assertEqual(classify(alternative), ("full_failed", 2, 3, None))
        self.assertEqual(check_table(alternative)[2], 10)
        self.assertEqual(classify([False, True, False, False, False, True, False, True])[0],
                         "nonmonotone")

    def test_fresh_conflict(self):
        events = ["F1/A -> STEP-00\nF1/B -> STEP-01", "Unrelated",
                  "Authoritative signal lexicon for ledger X: F1/A means gate=open; "
                  "F1/B means gate=closed.", "X F1/A. Current signed signal.",
                  "X F1/B. Current signed signal."]
        _, fixed, predictions, _, raw = predict(("fresh", events, probe()))
        self.assertEqual((fixed, len(predictions)), (0, 16))
        self.assertEqual(predictions[7]["output"]["action"], "STEP-00")
        self.assertEqual(predictions[15], raw)
        self.assertEqual(raw["output"]["decision"], "abstain")

    def test_native_alias_and_two_outcomes(self):
        events = ["task gate is open -> STEP-00\ntask gate is closed -> STEP-00",
                  "background", "gate called latch", "latch is open", "gate is closed"]
        result = predict(("source_native", events, probe()))
        rows, fixed, predictions, _, raw = result
        self.assertEqual((len(rows), fixed, len(predictions)), (2, 0, 16))
        self.assertEqual(predictions[7]["output"]["state"]["gate"], "open")
        self.assertEqual(predictions[5]["output"]["decision"], "abstain")
        self.assertEqual(predictions[-1], raw)
        ref = {"expected_action": "STEP-00", "expected_state": {"gate": "open"}}
        report = summarize({0: result}, {0: probe()}, {0: ref})
        self.assertGreater(report["counts"]["differing_bits"], 0)
        self.assertEqual(report["hist"]["rows_for_target"][2], 1)

    def test_overflow_stays_visible_in_original_order(self):
        events = ["task gate is open -> STEP-00"] + ["gate is open"] * 8
        _, fixed, predictions, removed, raw = predict(("source_native", events, probe()))
        self.assertEqual((fixed, len(predictions), len(removed)), (1, 256, 256))
        self.assertEqual(predictions[1], raw)
        self.assertEqual(predictions[1]["output"]["action"], "STEP-00")
        self.assertEqual(removed[1]["output"]["decision"], "abstain")
