"""Recompute the registered comparisons without installing the simulator."""
import csv
import json
from pathlib import Path
from statistics import fmean
import unittest

from experiments.handover.scores import paired
from experiments.loops.diagnostics import threshold

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "loops" / "results"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class TestLoopsArchive(unittest.TestCase):
    def test_identical_window_and_strict_choice(self):
        check = load("boss_bounds")
        p, q = check["histories"]
        self.assertEqual(p[:97], q[:97])
        self.assertEqual((p[97:99], q[97:99]), ("10", "66"))
        self.assertEqual(p[99:], q[99:])
        self.assertEqual(len(p[99:]), 174)
        a, b = [check["results"][k] for k in ("active", "sham")]
        for arm in (a, b):
            lower = arm["lower_bounds"]
            self.assertEqual(len(arm["witness"]), min(lower))
            self.assertEqual(lower.count(min(lower)), 1)
            self.assertEqual(lower.index(min(lower)), int(arm["witness"][0]))
        self.assertNotEqual(a["witness"][0], b["witness"][0])
        self.assertEqual(min(x+y for x, y in zip(a["lower_bounds"], b["lower_bounds"])),
                         2*len(check["common"]))
        self.assertEqual(check["blind_steps"] - check["informed_steps"], 1)
        self.assertGreater(min(check["common_scores"]), 0)
        self.assertFalse(load("visit_deadline")["forced"])

    def test_frozen_primary(self):
        for split, start in (("boss", 560000), ("visit", 570000)):
            rows = records(split + "_native")
            data = load(split + "_summary")["native"]
            self.assertEqual([int(r["seed"]) for r in rows], list(range(start, start + 3072)))
            for key, result in data["methods"].items():
                self.assertEqual(result["reward"], fmean(float(r[key+"_reward"]) for r in rows))
                for name in ("steps", "timeout", "success"):
                    self.assertEqual(result[name], sum(int(r[key+"_"+name]) for r in rows))
                self.assertFalse(any(int(r[key+"_timeout"]) and int(r[key+"_success"]) for r in rows))
            test = paired([float(r["paired_reward"]) - float(r["expert_reward"]) for r in rows])
            test["passed"] = int(test["won"] and data["methods"]["paired"]["harms"] == 0)
            self.assertEqual(test, data["paired_vs_expert"])
            rules = load("train_model")["models"]
            for r in rows:
                for method, table in rules.items():
                    expected = bool(int(r["called"]) and table[r["verb"]] & int(r["mask"]))
                    self.assertEqual(int(r[method + "_skip"]), expected)

    def test_screening_and_cost(self):
        m = load("train_model")
        audit = load("train_blind")
        self.assertEqual(audit["screen"], m["screen_steps"])
        for k, rule in audit["models"].items():
            self.assertEqual(rule, m["models"][k])
            self.assertEqual(audit["steps"][k], m["costs"][k]["steps"])
        self.assertEqual(audit["different_screen"], {"clean": 0, "single": 0})
        self.assertLessEqual(m["costs"]["direct_budget"]["steps"], m["costs"]["paired"]["steps"])

    def test_no_distance_filter(self):
        data = load("train_optimal")
        unfiltered = data["without_distance_pruning"]
        main = next(r for r in data["trials"] if r["seed"] == unfiltered["seed"])
        self.assertFalse(set(main["active"]["first"]) & set(main["sham"]["first"]))
        for arm in ("active", "sham"):
            q = unfiltered[arm]
            for k in ("optimal_remaining", "optimal_suffixes", "first", "reward"):
                self.assertEqual(q[k], main[arm][k])
            self.assertEqual(q["search_steps"], 7 * sum(q["expanded_per_depth"]))
        self.assertEqual(main["active"]["prefix"][main["moment"]+2:],
                         main["sham"]["prefix"][main["moment"]+2:])

    def test_error_threshold(self):
        self.assertAlmostEqual(threshold(.01, -.99), .01)
        with self.assertRaises(ValueError):
            threshold(.01, .05)
        for split in ("train", "boss", "visit"):
            for row in records(split + "_pairs"):
                if row["flip"] != "True":
                    continue
                gain, loss = float(row["da"]), float(row["ds"])
                p = threshold(gain, loss)
                self.assertAlmostEqual((1-p)*gain + p*loss, 0)
