from itertools import combinations
from unittest import TestCase

from experiments.obligations.reference import feasible, minimum


class ObligationReferenceTests(TestCase):
    def test_empty_and_finished(self):
        self.assertTrue(feasible(()))
        self.assertTrue(feasible(({}, {})))
        self.assertEqual(minimum(()), 0)
        self.assertEqual(minimum((({},), ({},))), 1)
        self.assertFalse(feasible(({}, {4: 0})))

    def test_triangle_needs_two_messages(self):
        rows = ({0: 0, 1: 0}, {0: 1, 2: 0}, {1: 1, 2: 1})
        for pair in combinations(rows, 2):
            self.assertTrue(feasible(pair))
        self.assertFalse(feasible(rows))
        self.assertEqual(minimum(tuple((row,) for row in rows)), 2)
        self.assertIsNone(minimum((rows,)))

    def test_adaptive_second_action_and_failing_branch(self):
        # After action 0, each branch has a different legal second action.
        rows = (
            {0: 0, 1: 0, 3: 0}, {0: 0, 1: 1, 4: 0},
            {0: 1, 2: 0, 5: 0}, {0: 1, 2: 1, 6: 0},
        )
        original = tuple(row.copy() for row in rows)
        self.assertTrue(feasible(rows))
        self.assertEqual(minimum((rows[:2], rows[2:])), 1)
        self.assertEqual(rows, original)
        broken = (*rows[:3], {0: 1, 2: 0, 6: 0})
        self.assertFalse(feasible(broken))
        self.assertIsNone(minimum((broken[:2], broken[2:])))

    def test_constant_replies_cannot_resolve_different_goals(self):
        rows = ({0: 9, 1: 8, 2: 7}, {0: 9, 1: 8, 3: 6})
        self.assertFalse(feasible(rows))
        self.assertEqual(minimum(((rows[0],), (rows[1],))), 2)
        self.assertIsNone(minimum((rows,)))

    def test_partition_can_require_reconsidering_first_pair(self):
        # Only pairs AB, AC and BD can share. Taking AB first costs three.
        a, b, c, d = {0: 0, 1: 0}, {0: 1, 2: 0}, {1: 1, 3: 0}, {2: 1, 4: 0}
        self.assertEqual(minimum(((a,), (b,), (c,), (d,))), 2)
        self.assertEqual(minimum(((a, b), (c,), (d,))), 3)
