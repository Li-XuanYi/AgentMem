"""Check the finite search and the frozen control groups without MiniGrid."""
import csv
import itertools
import json
from pathlib import Path
import unittest

from experiments.omission.rules import ALL, N, WORD, advance, describe, members, step, update

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "omission" / "results"


class OmissionTest(unittest.TestCase):
    def test_every_truth_table_and_constraint(self):
        self.assertEqual(N, 3136)
        for event in range(4):
            inputs = sum(WORD[event] << (64*i) for i in range(49))
            for q in range(2):
                after = update(q * ALL, inputs)
                for i in members(ALL):
                    x, y, mask, table = describe(i)
                    self.assertEqual((x, y), divmod(i//64, 7))
                    detection = int(event & mask == mask)
                    self.assertEqual((after >> i) & 1, advance(q, detection, table))

    def test_scalar_and_packed(self):
        class Grid:
            def __getitem__(self, xy):
                i, j = xy
                return (i % 3, j % 4, 0)

        im = Grid()
        for target in ((1, None), (2, 3)):
            events = 0
            for i, j in itertools.product(range(7), repeat=2):
                t, c, _ = im[i, j]
                m = int(t == target[0]) + 2 * int(target[1] in (None, c))
                events |= WORD[m] << (64*(7*i+j))
            for q in (0, 1):
                state = update(q * ALL, events)
                for k in range(N):
                    self.assertEqual(step(q, im, target, k), (state >> k) & 1)

    def test_first_hit_censoring(self):
        def run(table, trace):
            state = 0
            for x in trace:
                state = advance(state, x, table)
                yield state
        fit = [k for k in range(16)
               if all(list(run(k, [0]*n + [1])) == [0]*n + [1] for n in range(8))]
        self.assertEqual(fit, [2, 6, 10, 14])
        signatures = {(list(run(k, [1, 0]))[-1], list(run(k, [1, 1]))[-1]) for k in fit}
        self.assertEqual(len(signatures), 4)

    def test_frozen_fit(self):
        fit = json.loads((RESULTS / "fit.json").read_bytes())
        models = fit["models"]
        self.assertEqual(models["whole"]["solutions"], 1)
        self.assertEqual(models["whole"]["rule"], [3, 5, 3, 14])
        self.assertEqual([describe(i)[3] for i in models["single"]["ids"]], [2, 6, 10, 14])
        self.assertEqual(models["whole"]["ids"], models["prefix"]["ids"])
        self.assertEqual(models["prefix"]["loss"], fit["train"]["later"]["late_success"])
        for m in models.values():
            self.assertEqual(m["ids"], sorted(set(m["ids"])))
            self.assertEqual(m["solutions"], len(m["ids"]))
            self.assertEqual(m["program"], m["ids"][0])
            self.assertEqual(m["rule"], list(describe(m["program"])))
        for k in ("direct_cap", "passive_cap"):
            self.assertLessEqual(models[k]["steps"], models["whole"]["steps"])
        for key in ("branches", "steps"):
            self.assertEqual(fit["spent"][key], sum(p[key] for p in fit["spent"]["by_pool"].values()))

    def test_public_pairing(self):
        report = json.loads((RESULTS / "summary.json").read_bytes())
        with (RESULTS / "paired.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["seed"]) for r in rows], list(range(491000, 493048)))
        gains = []
        for row in rows:
            gains.append(float(row["learned_reward"]) - float(row["expert_reward"]))
            src = "omit" if row["skip"] == "1" else "expert"
            for k in ("reward", "steps"):
                self.assertEqual(row["learned_" + k], row[src + "_" + k])
            if row["called"] == "1":
                self.assertEqual(bool(row["hits"]), row["skip"] == "1")
        expected = report["comparison"]
        self.assertAlmostEqual(expected["avg_delta"], sum(gains)/len(rows))
        self.assertEqual(expected["better"], sum(x > 0 for x in gains))
        self.assertEqual(expected["worse"], sum(x < 0 for x in gains))
        self.assertEqual(expected["steps_saved"],
                         sum(int(r["expert_steps"]) - int(r["learned_steps"]) for r in rows))

    def test_posthoc_replays(self):
        replay = json.loads((RESULTS / "contrast.json").read_bytes())
        self.assertEqual([v["saved"] for v in replay["single"].values()], [0, 111, 0, 347])
        self.assertEqual(len(replay["counterexamples"]), 14)
        for r in replay["counterexamples"]:
            a, b, c, d = r["hits"]
            switch = max(a[0], b[0])
            self.assertEqual(r["switch"], switch)
            self.assertLess(max(c), switch)
            self.assertGreaterEqual(max(d), switch)
        case = replay["longest"]
        a, b, c, d = case["hits"]
        self.assertEqual(a[0] - max(t for t in b if t <= a[0]), 109)
