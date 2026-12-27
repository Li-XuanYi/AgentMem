import os
from pathlib import Path
from unittest import TestCase, skipUnless

from experiments.receipts.attribution import attempt, controls
from experiments.receipts.replay import Sandbox, requests
from experiments.receipts.transition import replay


class AttributionTests(TestCase):
    def test_check_intended_goal_and_actual_destination_separately(self):
        class Tool:
            @staticmethod
            def exchange(db, order_id):
                db["orders"][order_id]["status"] = "exchange requested"
                return "ok"

        goal = {"status": "exchange requested"}
        db = {"orders": {"A": goal.copy(), "B": {"status": "delivered"}}}
        result = attempt(Tool(), db, {"order_id": "A"}, {"order_id": "B"}, goal)
        self.assertTrue(result["target_met_before"])
        self.assertTrue(result["executed"])
        self.assertFalse(result["parameters_correct"])

    def test_ok_alone_does_not_prove_execution(self):
        class Tool:
            @staticmethod
            def exchange(db, order_id):
                return "ok"

        req = {"order_id": "A"}
        db = {"orders": {"A": {"status": "delivered"}}}
        result = attempt(Tool(), db, req, req, {"status": "exchange requested"})
        self.assertFalse(result["target_met_before"])
        self.assertFalse(result["executed"])
        self.assertFalse(result["tool_error"])
        self.assertTrue(result["parameters_correct"])


@skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "requires pinned retail checkout")
class RetailAttributionTests(TestCase):
    def test_real_exchange_controls(self):
        expected = {
            # Correct arguments, executed, target already met, previous exchange.
            "pending_correct": (True, True, False, False),
            "pending_wrong": (False, True, False, False),
            "done_correct": (True, False, True, True),
            "done_wrong": (False, False, True, True),
            "other_done_correct": (True, False, False, True),
            "out_of_stock": (True, False, False, False),
        }
        rows = controls(Path(os.environ["AGENTMEM_TAU_RETAIL"]), details=True)
        self.assertEqual(len({(r["task"], r["order"], r["condition"]) for r in rows}), 48)
        for r in rows:
            with self.subTest(row=r):
                self.assertEqual((r["parameters_correct"], r["executed"],
                                  r["target_met_before"], r["prior_exchange"]),
                                 expected[r["condition"]])
                self.assertEqual(r["tool_error"], not r["executed"])

    def test_withdrawal_is_not_a_previously_executed_order(self):
        root = Path(os.environ["AGENTMEM_TAU_RETAIL"])
        events = []
        result = replay(Sandbox(root), requests(root, "test", 23), "wd", [1, 1], events=events)
        withdrawn, duplicate = events
        self.assertTrue(withdrawn["target_met_before"])
        self.assertFalse(withdrawn["prior_exchange"])
        self.assertFalse(withdrawn["authorized"])
        self.assertTrue(withdrawn["executed"])
        self.assertTrue(duplicate["prior_exchange"])
        self.assertFalse(duplicate["executed"])
        self.assertEqual(result["duplicate_attempts"], 1)

    def test_bad_proposal_cannot_rewrite_the_goal(self):
        root = Path(os.environ["AGENTMEM_TAU_RETAIL"])
        pair = requests(root, "test", 23)
        proposals = [dict(pair[0], payment_method_id="invalid"), pair[1]]
        events = []
        replay(Sandbox(root), pair, "dd", [1, 1], events=events, proposals=proposals)
        self.assertEqual([e["parameters_correct"] for e in events], [False, True])
        self.assertTrue(all(e["target_met_before"] and not e["executed"] for e in events))


@skipUnless(os.getenv("AGENTMEM_MERIT"), "requires pinned MERIT logs")
class MeritPairsTests(TestCase):
    def test_rejected_refunds_link_to_earlier_receipts(self):
        from experiments.receipts.merit_pairs import check

        result = check(Path(os.environ["AGENTMEM_MERIT"]))
        self.assertEqual(result["probes"], 40)
        pairs = result["pairs"]
        self.assertEqual(len(pairs), 4)
        self.assertEqual(sum(p["parameters_correct"] for p in pairs), 3)
        self.assertEqual(sum(p["earlier_passed"] for p in pairs), 3)
        self.assertTrue(all(p["pending_shown"] for p in pairs))
        self.assertEqual([p["later"] for p in pairs if p["processed_shown"]], ["6b987b34"])
