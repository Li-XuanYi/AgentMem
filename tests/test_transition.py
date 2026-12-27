import os
from pathlib import Path
from unittest import TestCase, skipUnless

from experiments.receipts.replay import Sandbox, requests
from experiments.receipts.transition import changes, replay


class TransitionTests(TestCase):
    def test_no_cancellation(self):
        before = dict(duplicate_attempts=1, omitted=0, wrong_withdrawal=0,
                      omitted_orders=0, revoked_orders=0)
        after = dict(before, duplicate_attempts=0, omitted=1, omitted_orders=1)
        change = changes(before, after)
        self.assertEqual(change["any_up"], 1)
        self.assertEqual(change["duplicate_attempts_down"], 1)
        self.assertEqual(change["omitted_up"], 1)
        self.assertEqual(changes(before, before)["any_order_up"], 0)

    @skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "requires pinned retail checkout")
    def test_case_flag_hides_second_omission(self):
        root = Path(os.environ["AGENTMEM_TAU_RETAIL"])
        sim, pair = Sandbox(root), requests(root, "test", 23)
        before = replay(sim, pair, "pp", [1, 0])
        after = replay(sim, pair, "pp", [0, 0])
        self.assertEqual((before["solved"], after["solved"]), (0, 0))
        delta = changes(before, after)
        self.assertEqual(delta["any_up"], 0)
        self.assertEqual(delta["any_order_up"], 1)
        self.assertEqual(delta["omitted_orders_delta"], 1)
        both = replay(sim, pair, "dw", [1, 1])
        self.assertEqual((both["duplicate_attempts"], both["wrong_withdrawal"]), (1, 1))
        self.assertEqual(replay(sim, pair, "dw", [0, 0])["solved"], 1)
