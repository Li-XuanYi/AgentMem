import unittest

from experiments.dissent import limits


class SchedulingTests(unittest.TestCase):
    def test_shortest_proof_not_optimal_schedule(self):
        for case in limits.examples():
            self.assertEqual((case["greedy"], case["optimal"], case["exact_tail"]), (4, 3, 3))
            self.assertLessEqual(max(case["paths"]), case["optimal"])
