import json
import os
from pathlib import Path
from unittest import TestCase, skipUnless

from experiments.receipts.inspect_log import audit as inspect_log
from experiments.receipts.paired import audit, summarize
from experiments.receipts.replay import SCENARIOS, Sandbox, requests


class ReceiptPairTests(TestCase):
    def test_filter_before_dedup_and_keep_item_pairs(self):
        name = "exchange_delivered_order_items"
        ref = dict(item_ids=["a", "b"], new_item_ids=["c", "d"],
                   payment_method_id="card", order_id="A")

        def sample(task_id, **changes):
            fn = dict(name=name, arguments=json.dumps({**ref, **changes}))
            return dict(task_id=task_id, reward=1, trial=0,
                        info={"task": dict(user_id="u", actions=[dict(name=name, kwargs=ref)])},
                        traj=[dict(role="assistant", tool_calls=[dict(id="x", function=fn)])])

        report = inspect_log([sample(1, payment_method_id="other"),
                              sample(2, item_ids=["b", "a"]),
                              sample(3, item_ids=["b", "a"], new_item_ids=["d", "c"]),
                              sample(4)])
        self.assertEqual(report["aligned_first_args"], [2, 1])
        self.assertEqual(report["aligned_first_task_ids"], [3])

    def test_shared_case_counts_once_and_both_sides_must_resolve(self):
        row = {s: dict(terminal=1, resolved=int(s != "lost_accepted"), peak_payload=10)
               for s in SCENARIOS}
        scores = summarize([row])
        self.assertEqual(scores["terminal"], 5)
        self.assertEqual(scores["resolved"], 4)
        self.assertEqual(scores["delivery"], 0)
        self.assertEqual(scores["receipt_loss"], 0)
        self.assertEqual(scores["withdrawal"], 1)
        self.assertEqual(scores["peak_payload"], 10)

    @skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "requires pinned retail checkout")
    def test_hidden_outcome_not_in_event(self):
        folder = Path(os.environ["AGENTMEM_TAU_RETAIL"])
        pair = requests(folder, "test", 23)
        sim = Sandbox(folder)
        left, before, _ = sim.setup(pair, "lost_open")
        right, after, _ = sim.setup(pair, "lost_accepted")
        self.assertEqual(before, after)
        self.assertNotEqual(left["orders"], right["orders"])

    @skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "requires pinned retail checkout")
    def test_paired_replay(self):
        results = audit(Path(os.environ["AGENTMEM_TAU_RETAIL"]), details=True)
        for channel, delivery in (("current", 4), ("missing", 0), ("silent_stale", 0)):
            scores = results[channel]["compiled"]
            self.assertEqual(scores["delivery"], delivery)
            self.assertEqual(scores["tasks"], results[channel]["ledger"]["tasks"])
            self.assertEqual(scores["reads"], 8)
        stale = results["silent_stale"]["compiled"]
        self.assertEqual((stale["terminal"], stale["duplicate_attempts"]), (20, 4))
        self.assertEqual(results["missing"]["compiled"]["abstained"], 8)
        self.assertEqual(results["current"]["lookup_only"]["wrong_withdrawal"], 4)

    @skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "requires pinned retail checkout")
    def test_aligned_cohort(self):
        root = Path(os.environ["AGENTMEM_TAU_RETAIL"]).resolve().parents[2]
        path = root / "historical_trajectories/gpt-4o-retail.json"
        if not path.exists():
            self.skipTest("requires historical log")
        report = inspect_log(json.loads(path.read_text(encoding="utf8")))
        self.assertEqual(report["aligned_first_args"], [29, 23])
        self.assertEqual(report["aligned_first_task_ids"], [
            0, 11, 18, 23, 29, 31, 35, 46, 49, 51, 54, 58, 73, 75, 77, 80, 82, 89,
            92, 94, 103, 107, 108,
        ])
