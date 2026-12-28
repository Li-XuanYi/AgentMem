"""Verify exact-replay tables and integer upper bounds without a solver."""
from copy import deepcopy
import json
import unittest

from experiments.repeated import fixed


class FixedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads(fixed.FILE.read_text("utf8"))
        cls.cases = {name: fixed.Replay(planner()[1])
                     for name, planner in fixed.PLANNERS.items()}

    def test_exact_bounds_and_tables(self):
        for name, independent, repeated in (("optimum", 55, 54), ("registered", 39, 39)):
            with self.subTest(planner=name):
                record, case = self.records[name], self.cases[name]
                self.assertEqual(fixed.check_bound(case, [], record["independent"]), independent)
                self.assertEqual(fixed.audit(case, record), repeated)
                mask = case.mask(record["proposals"][-1])
                parts = case.partition(mask, 0, fixed.STEPS)
                self.assertEqual(case.emit(parts), record["program"])

    def test_cross_layer_obstruction(self):
        record, case = self.records["optimum"], self.cases["optimum"]
        self.assertEqual(len(record["cuts"]), 2)
        for cut in record["cuts"]:
            mask = case.mask(cut["boards"])
            self.assertEqual((cut["depth"], mask.bit_count()), (9, 15))
            self.assertIsNotNone(case.partition(mask, 2, 3))
            self.assertIsNotNone(case.partition(mask, 3, 4))
            self.assertIsNone(case.partition(mask, 2, 4))

    def test_conflict_stops_at_first_distinct_reply(self):
        x = ((0, 1), (1, 2))
        self.assertTrue(fixed.conflict(x, ((0, 1), (2, 0)), 0))
        self.assertFalse(fixed.conflict(x, ((0, 0), (2, 0)), 0))
        self.assertTrue(fixed.conflict(x, ((0, 0), (2, 0)), 1))

    def test_tampered_proof_and_program(self):
        record, case = self.records["optimum"], self.cases["optimum"]
        proof = deepcopy(record["independent"])
        proof["weights"] = [0]*len(proof["weights"])
        with self.assertRaises(AssertionError):
            fixed.check_bound(case, [], proof)
        changed = deepcopy(record)
        for row in changed["program"]["layers"][0]:
            row[0] = (row[0]+1) % 16
        with self.assertRaises(AssertionError):
            fixed.audit(case, changed)


if __name__ == "__main__":
    unittest.main()
