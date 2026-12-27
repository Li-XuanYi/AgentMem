"""Reproduce the collaborator's order-level finding without raw log exports."""

from itertools import product
import json
import os
from pathlib import Path
import unittest

from experiments.relational.orderwise import ACTIONS, STATES, harms, mask_table, partitions, run


class OrderChecks(unittest.TestCase):
    def test_partition_sizes(self):
        self.assertEqual([sum(1 for _ in partitions(9, k)) for k in range(1, 5)],
                         [1, 255, 3025, 7770])

    def test_repair_witnesses_match_named_errors(self):
        values = {s: [int(not any(harms(s, a))) for a in ACTIONS] for s in STATES}
        masks = mask_table(values)
        for s, i, j in product(STATES, range(4), range(4)):
            expected = all(old != int(state == "p") or new == old
                           for state, old, new in zip(s, ACTIONS[i], ACTIONS[j]))
            self.assertEqual(j in masks[s, i], expected)
        self.assertEqual(sum(harms(("p", "p"), (0, 0))), 2)
        self.assertEqual(sum(harms(("p", "p"), (1, 0))), 1)

    @unittest.skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "optional pinned sandbox")
    def test_full_rerun(self):
        result = run()
        archived = Path(__file__).resolve().parents[1]/"experiments/relational/orderwise.json"
        self.assertEqual(result, json.loads(archived.read_text(encoding="utf8")))
        training, total = result["training"], result["total"]
        self.assertEqual(total["protected"]["correct_orders"], 312)
        self.assertEqual(total["protected"]["worse_on_both"], 60)
        self.assertEqual(total["per_order_2"], total["no_more_harm"])
        self.assertEqual(total["direct"], total["per_order_2"])
        self.assertEqual([training[f"per_order_{k}"]["feasible"] for k in (2, 3, 4)], [1, 43, 294])
        self.assertEqual(total["per_order_3"]["changed"], 48)
        self.assertEqual(total["per_order_3"]["new_errors"], 0)
        self.assertEqual(total["per_order_4"]["new_errors"], 8)
        self.assertEqual(total["per_order_4_tie_2"]["solved"], 216)
