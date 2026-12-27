import json
import unittest

from experiments.decision_memory.tools.queue import FIXTURE, HERE, LOGS, packed, split, terminal
from experiments.decision_memory.tools.replay import ARMS, branch, compare, fit, run, unique


def outcome(task, tool, bits):
    return dict(tag=("model", task, 0), tool=tool, binding=(1, -1), **dict(zip(ARMS, bits)))


class TerminalTools(unittest.TestCase):
    def test_suffix_is_boundary_only(self):
        fn = dict(name="modify_pending_order_items", arguments={})
        call = dict(role="assistant", tool_calls=[dict(function=fn)])
        trace = [call, dict(role="tool", content="ignored"), dict(role="assistant"),
                 dict(role="user", content="###STOP###")]
        self.assertEqual(terminal(trace), [call])
        self.assertEqual(terminal(trace + [call]), "no_immediate_stop")
        self.assertEqual(terminal(trace[:-1]), "no_immediate_stop")

    def test_arms_only_change_last_proposal(self):
        plan = [("read", {}), ("write", dict(new_item_ids=["a", "b"]))]
        proposal = dict(index=1, variants=("c", "d"))
        for arm, expected in (("replace", "c"), ("unrelated", "d"), ("original", "b")):
            changed = branch(plan, proposal, arm)
            self.assertEqual(changed, [plan[0], ("write", dict(new_item_ids=["a", expected]))])
        self.assertEqual(branch(plan, proposal, "skip"), plan[:-1])
        self.assertEqual(plan[-1][1]["new_item_ids"], ["a", "b"])

    def test_credit_and_training_boundary(self):
        win = outcome(0, "exchange", (0, 1, 0, 0))
        loss = outcome(5, "modify", (1, 0, 0, 0))
        self.assertTrue(unique(win))
        self.assertFalse(unique({**win, "skip": 1}))
        self.assertFalse(unique({**win, "unrelated": 1}))
        self.assertFalse(fit([win])["reversal"])
        self.assertEqual(fit([win, loss])["reversal"], [((1, -1), "exchange")])
        with self.assertRaises(ValueError):
            fit([outcome(1, "test", (1, 0, 0, 0))])

    def test_repeated_trials_are_not_independent(self):
        win = outcome(1, "exchange", (0, 1, 0, 0))
        loss = outcome(2, "modify", (0, 0, 1, 0))
        paired = compare([win] * 4 + [loss], "replace", "skip")
        self.assertEqual((paired["fixed"], paired["broken"]), (4, 1))
        self.assertEqual((paired["mean_delta"], paired["p_flip"]), (0, 1))
        self.assertIsNone(compare([], "replace", "skip"))

    def test_accounting(self):
        lock = json.loads((HERE / "queue.json").read_bytes())
        audit = json.loads((HERE / "result.json").read_bytes())
        for name in ("dev", "test"):
            part, result = lock[name], audit[name]
            self.assertEqual(sum(part["excluded"].values()) + result["n"], part["traces"])
            self.assertEqual(part["ids"], [row[:3] for row in result["trials"]])
            self.assertTrue(all(split(t) == name for _, t, _ in part["ids"]))
            self.assertEqual(result["prior_receipt_text_mismatches"], 0)
            for i, arm in enumerate(ARMS):
                self.assertEqual(result["passed"][arm], sum(r[6+i] for r in result["trials"]))
                if arm != "skip":
                    self.assertEqual(result["rejects"][arm], 0)

    @unittest.skipUnless((FIXTURE / "data/orders.json").exists()
                         and (LOGS / "gpt-4o-retail.json").exists(), "local tau-bench fixture absent")
    def test_reproduce_with_original_tools(self):
        self.assertEqual(packed(run()), packed(json.loads((HERE / "result.json").read_bytes())))
