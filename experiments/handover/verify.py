"""Optional integration tests with the pinned upstream simulator available."""
import json
import unittest

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import generate_world

from .codec import PRIORITIES, candidates, pack, profile, unpack
from .policy import arrivals, simulate
from .runner import OUT, same
from .sensitivity import consistent
from .source import oracle, run
from .support import possible


def archive(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf8"))


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = generate_world(100, 14)
        cls.past, cls.points, cls.traces = run(cls.world)

    def test_consistency_and_exact_replay(self):
        inbox, cutoffs, _ = arrivals(self.world)
        self.assertTrue(same(self.past, oracle.oracle_run(self.world)))
        self.assertTrue(same(self.past, simulate(inbox, cutoffs, "full")[0]))
        for days in self.points.values():
            for d, case in days.items():
                row = case.report(d)
                full = pack(case, row, "full")
                self.assertEqual(unpack(full, "full"), case)
                base = pack(case, row, "base")
                for name in ("radix", "recent", "error", PRIORITIES[2]):
                    blob = pack(case, row, name)
                    self.assertEqual(blob[:-1], base)
                    self.assertEqual(consistent(blob, name).report(d), row)
                for _, _, code in candidates(tuple(profile(case, row))):
                    self.assertEqual(unpack(base, "base", [code]),
                                     unpack(base + bytes([code]), PRIORITIES[0]))

    def test_support_on_external_inputs(self):
        count = 0
        for key, events in self.traces.items():
            for day, seq in events.items():
                self.assertEqual(len(seq), 1)
                if day > min(events):
                    self.assertTrue(possible(self.points[key][day - 1], seq[0]))
                    count += 1
        self.assertEqual(count, 444)

    def test_support_filters_and_ledger(self):
        for label in ("fresh", "paper"):
            base = archive(label + "_witnesses")
            supported = archive(label + "_supported")
            actions = archive(label + "_action")
            self.assertLessEqual(actions["replay"]["pairs"], supported["replay"]["pairs"])
            self.assertLessEqual(supported["replay"]["pairs"], base["replay"]["pairs"])
            for item in (base, supported, actions):
                self.assertEqual(item["case_days"], base["case_days"])
                self.assertLessEqual(item["natural"]["pairs"], item["replay"]["pairs"])
            for row in archive(label + "_projection")["policies"].values():
                self.assertEqual(row["after"], 0)

    def test_one_write_intervention(self):
        runs = archive("one_write")["runs"]
        learned, = [r for r in runs if r["original"]]
        self.assertEqual(learned["action_errors"], [12, 14])
        fixed, = [r for r in runs if not r["action_errors"]]
        self.assertEqual(fixed["code"], 22)
        self.assertEqual(fixed["report_errors"], [11, 12, 13])
        for r in runs:
            self.assertEqual([d["events"] for d in r["trace"]],
                             [d["events"] for d in learned["trace"]])
