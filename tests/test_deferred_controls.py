"""Independent checks for the two supplemental diagnostics."""

import json
import unittest
from itertools import product
from pathlib import Path
from random import Random

from experiments.deferred.followup import aggregate
from experiments.deferred.pool import branches, policy, profiles
from experiments.deferred.summary import consume
from experiments.deferred.synthesis import Trial


class Supplemental(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]/"experiments"/"deferred"

    def test_projected_profiles_against_direct_truth_tables(self):
        samples = [(0,), (0, 1, 1), (0, 0, 1)]
        pending = [(1,), (0, 1), (0, 1, 0, 0), (1, 0, 1, 1, 0)]
        labels = [1, 1, 0]

        def seal(w):
            return consume(2, [1 << j for j in w])

        def execute(w, gate, table):
            bit = state = 0
            for letter in w:
                state = table[(letter + bit*2)*2 + state]
                bit ^= gate[letter]
            return state

        data = [Trial(seal(w), 0, y, 1) for w, y in zip(samples, labels)]
        answers, info = profiles(data, [(seal(w), 0) for w in pending])
        brute = set()
        for gate in product(range(2), repeat=2):
            for table in product(range(2), repeat=8):
                if all(execute(w, gate, table) == y for w, y in zip(samples, labels)):
                    brute.add(sum(execute(w, gate, table) << i for i, w in enumerate(pending)))
        self.assertEqual(set(answers), brute)
        self.assertEqual(info["profiles"], len(brute))

    def test_schedule_and_conditional_certainty(self):
        rng = Random(27)
        for _ in range(50):
            n = 6
            answers = sorted(set(rng.randrange(1 << n) for _ in range(12)))
            choices = policy(answers, n, rng)
            guaranteed = []
            for i in range(n):
                cert = branches(answers, n, i)
                for label, mask in cert.items():
                    group = [r for r in answers if (r >> i) & 1 == label]
                    for j in range(n):
                        same = len({(r >> j) & 1 for r in group}) == 1
                        self.assertEqual(bool(mask & (1 << j)), same)
                guaranteed.append(min(m.bit_count()-1 for m in cert.values()))
            self.assertEqual(guaranteed[choices["guaranteed"]], max(guaranteed))

    def test_accounting(self):
        follow = json.loads((self.root/"followup.json").read_text("utf8"))
        self.assertEqual(follow["total"], aggregate(follow["rows"]))
        self.assertEqual([r["seed"] for r in follow["rows"]], list(range(100, 124)))
        for row in follow["rows"]:
            base = row["results"]["initial"]
            for name, scores in row["results"].items():
                self.assertEqual(scores["odd"]+scores["even"], base["odd"]+base["even"]+
                                 scores["fixed"]-scores["broken"])
                if name != "initial":
                    self.assertEqual(sum(scores.get(m, 0) for m in ("calls", "missing", "invalid")), 1)
        pool = json.loads((self.root/"pool.json").read_text("utf8"))
        self.assertEqual([r["seed"] for r in pool["rows"]], list(range(200, 212)))
        for name, total in pool["totals"].items():
            for field in total:
                self.assertEqual(total[field], sum(r["scores"][name][field] for r in pool["rows"]))
            self.assertEqual(total["correct"], pool["initial"]+total["fixes"]-total["breaks"])
            self.assertLessEqual(total["worst"], total["actual"])
