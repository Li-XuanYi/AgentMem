"""Independent checks on the post-review scheduling audit."""

import json
from pathlib import Path
import unittest

from experiments.within import schedule
from experiments.within.design import bit, signature


class TestSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = schedule.run()

    def test_exhaustive_costs(self):
        path = Path(schedule.__file__).with_suffix(".json")
        self.assertEqual(json.loads(json.dumps(self.report)), json.loads(path.read_text("utf-8")))
        self.assertEqual(self.report["candidate_sets"], 3**9)
        curves = self.report["schedules"]
        opt, fixed, greedy, uniform = [curves[k]["bits"]["mean_sum"]
                                      for k in ("adaptive", "fixed", "greedy", "uniform")]
        self.assertLess(opt, fixed)
        self.assertLess(fixed, greedy)
        self.assertLess(greedy, uniform)
        dep = self.report["deployment"]
        def total(name, n):
            return dep[name]["shared_sum"] + n * dep[name]["record_sum"]
        threshold = dep["strict_break_even_records"]
        self.assertLess(total("adaptive", threshold), total("fixed", threshold))
        self.assertGreaterEqual(total("adaptive", threshold-1), total("fixed", threshold-1))
        self.assertGreater(dep["adaptive"]["shared_bytes"][0], dep["fixed"]["shared_bytes"][0])

    def test_nonempty_witnesses(self):
        audit = self.report["adaptive_pair_audit"]
        self.assertGreater(audit["merged"], 0)
        self.assertEqual(audit["merged"], audit["refused"])
        for kind, row in audit["examples"].items():
            self.assertTrue(row["suffix"])
            follow = tuple(row["suffix"])
            first, second = tuple(row["first"]), tuple(row["second"])
            for law in range(512):
                if (law & row["asked"]) != row["ones"]:
                    continue
                def diff(suffix):
                    return bit(law, signature(3, 2, first+suffix)[-1] ^
                               signature(3, 2, second+suffix)[-1])
                self.assertEqual(diff(()), 0)
                accepts = bit(law, 1 << row["index"]) == row["accept"]
                self.assertEqual(diff(follow), int(not accepts))
                if accepts:
                    self.assertFalse(any(diff((i,)) for i in range(3)))
            self.assertEqual(kind == "merge", row["accept"] == row["reply"])
