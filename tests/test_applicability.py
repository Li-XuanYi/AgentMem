import json
from pathlib import Path
import unittest

from experiments.applicability import study as s


class TestApplicability(unittest.TestCase):
    def test_matched_environments(self):
        for r in s.REGIMES:
            rows = list(s.worlds(r))
            self.assertEqual(sum(i == j for _, i, _, j in rows)*2, len(rows))
            for k in (1, 2, 3):
                self.assertEqual(sum(row[k] for row in rows)*2, len(rows))
            for world in rows:
                pair, target, live, j = world
                raw = [pair % 2, pair // 2]
                for w in s.WRITERS:
                    cell, value, correct = s.observe(w, world)
                    self.assertEqual(cell % 8, target + 2*live + 4*j)
                    self.assertEqual((value, correct), (raw[j], live*raw[target]))
                self.assertLess(s.fixed(s.XOR), 1 << 36)
                self.assertEqual(s.step(s.fixed(s.XOR), world)[:2], (raw[target]*live, live))

    def test_all_boolean_writes_without_reader_templates(self):
        # Count minority labels after the most informative legal observation.
        # A query can be saved if the error bound is unchanged without it.
        for name in s.REGIMES:
            rows = list(s.worlds(name))
            expected = {"direct": (0, 4), "cross": (0, 8), "independent": (0, 16)}[name]
            scores = []
            for w in range(16):
                groups = {}
                for pair, i, live, j in rows:
                    key = (i, live, j, (w >> pair) & 1)
                    groups.setdefault(key, []).append(((pair >> j) & 1, live*((pair >> i) & 1)))
                def misses(group):
                    return min(sum(v != guess for _, v in group) for guess in [0, 1])
                lost = calls = 0
                for group in groups.values():
                    after = sum(misses([p for p in group if p[0] == x]) for x in [0, 1])
                    lost += after
                    if misses(group) > after:
                        calls += len(group)
                self.assertEqual((lost, calls), s.fit(w, s.observations(w, rows))[:2])
                scores.append((lost, calls))
            self.assertEqual(min(scores), expected)
            winners = {i for i, value in enumerate(scores) if value == expected}
            self.assertEqual(winners, {3, 5, 10, 12} if name == "direct" else {6, 9})
            if name == "cross":
                self.assertEqual(scores[s.B], (2, 0))

    def test_common_support(self):
        # p denotes the probability of a cross lookup given a valid request.
        # Loss is 1 for a wrong action and 0.1 for a query. Check both sides
        # of p=1/4 and include the tie, before any query-count tie break.
        for i in range(9):
            cases = list(s.worlds("direct"))*(8-i)+list(s.worlds("cross"))*i
            prices = {w: s.fit(w, s.observations(w, cases), unit=1)[0] for w in range(16)}
            self.assertEqual(prices[s.XOR], 64)
            self.assertEqual(prices[s.B], 32+16*i)
            self.assertEqual(min(prices.values()), min(64, 32+16*i))

    def test_transfer_and_reproduction(self):
        report = s.report()
        data = Path(s.__file__).with_name("results.json")
        self.assertEqual(report, json.loads(data.read_text(encoding="utf-8")))
        for train, test, ceiling in (("direct", "cross", 14), ("cross", "direct", 16)):
            d = report["regimes"][train]
            self.assertEqual(d["runs"]["learned"]["evaluations"][test]["success"], 12*48)
            self.assertEqual({x["success"] for x in d["posthoc_refit"][test].values()},
                             {ceiling})
            self.assertEqual(d["runs"]["learned"]["posthoc_refit"][test]["success"],
                             48*ceiling)
            for run in d["runs"].values():
                for dest, row in run["evaluations"].items():
                    self.assertEqual(row["success"]+row["false_execute"]+row["miss"], row["cases"])
                    base = report["regimes"][dest]["fixed"]["recent_B"]["success"]
                    self.assertEqual(row["success"]-48*base, row["repaired"]-row["regressed"])
