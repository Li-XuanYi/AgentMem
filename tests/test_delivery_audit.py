"""Check the independent capped table and the algorithm cost bookkeeping."""
import unittest
try:
    import numpy as np
    import scipy
except ImportError:
    raise unittest.SkipTest("delivery audit requires numpy and scipy")

from experiments.delivery_credit import audit, depth, actions, receipt


class AuditTests(unittest.TestCase):
    def test_cost_totals_do_not_count_questions_as_records(self):
        groups = audit.defaultdict(list)
        for g in ([0], [1, 2, 4], [2, 48, 49], [3, 4, 5], [-1]):
            audit.probe_data(g, np.full(50, 3), groups)
        for variant, values in groups.items():
            self.assertEqual(len(values), 5)
            for calls, visits, nbytes in values:
                self.assertEqual(nbytes, 3*visits-calls)
                self.assertGreaterEqual(visits, calls)
                if variant.isnumeric():
                    self.assertLessEqual(visits, int(variant)*calls)
        self.assertEqual(groups["5"][-1][0], 1081)

    def test_noise_free_budget_admission(self):
        for g in ([10, 21], [3, 5, 6], [0], [-1]):
            n = 50
            costs = np.arange(n)+20
            mark, stats = receipt.observe(n, g)
            rank, bits = actions.responses(n, mark, costs)
            slots, orders, _ = actions.layout(n)
            def oracle(move, size):
                prefix = list(move) + [i for i in range(n) if i not in move]
                return set(g).issubset(prefix[:size])
            top = depth.recover(n, 5, 2, 47, oracle)
            for i, slot in enumerate(slots):
                move = tuple(j for j in slot if j < n)
                self.assertEqual(depth.succeeds(n, 5, 2, top, move), bits[i, -1])
                self.assertEqual(rank[i], receipt.finish(n, mark, move))
            charged = actions.audit_bytes(g, costs, stats)
            self.assertGreaterEqual(charged["receipt_bytes"], int(sum(costs))-1)
