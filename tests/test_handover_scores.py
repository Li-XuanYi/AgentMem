"""Check the archived offline experiment without installing the upstream simulator."""
import csv
import json
from pathlib import Path
from statistics import fmean
import unittest

from experiments.handover.scores import paired


STUDY = Path(__file__).resolve().parents[1] / "experiments" / "handover"
OUT = STUDY / "results"


def load(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf8"))


class TestHandoverScores(unittest.TestCase):
    def test_sign_flip_and_zero_padding(self):
        same = paired([0.0] * 5)
        self.assertEqual((same["p"], same["won"], same["draws"]), (1, 0, 1))
        exact = paired([1.0] * 6 + [0.0] * 58)
        self.assertEqual(exact["p"], 2 / 64)
        self.assertEqual(exact["mean"], 6 / 64)
        self.assertEqual(exact["won"], 1)
        self.assertFalse(paired([-1.0] * 6)["won"])
        with self.assertRaises(ValueError):
            paired([float("nan")])

    def test_priorities_are_from_supplier_only_model(self):
        from itertools import permutations
        model = json.loads((STUDY / "model.json").read_text(encoding="utf8"))
        stats = model["supplier"]
        orders = list(permutations(range(4)))
        for mode, gain in (("short", "next"), ("learned", "gain")):
            rule = sorted(range(4), key=lambda k: -stats[gain + str(k)] / stats["n" + str(k)])
            self.assertEqual(orders[model["permutation_id"][mode]], tuple(rule))
        self.assertEqual(len(model["direct_losses"]), 24)
        self.assertEqual(model["permutation_id"]["direct"],
                         min(range(24), key=lambda j: model["direct_losses"][str(j)]))

    def test_official_aggregates_and_pairing(self):
        for split, seeds in (("paper", [9828, 1007, 4242]), ("fresh", range(541000, 541064))):
            with (OUT / (split + ".csv")).open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            archive = load(split + "_scores")
            self.assertEqual(len(rows), 9 * len(seeds))
            indexed = {(int(r["seed"]), r["policy"]): r for r in rows}
            for policy, summary in archive["policies"].items():
                sample = [indexed[i, policy] for i in seeds]
                for metric in ("transfer", "action", "report_exact", "score"):
                    self.assertEqual(fmean(float(r[metric]) for r in sample), summary[metric])
                for metric in ("transfer_due", "report_errors", "action_errors", "writes"):
                    self.assertEqual(sum(int(r[metric]) for r in sample), summary[metric])
            for seed in seeds:
                self.assertEqual(float(indexed[seed, "full"]["score"]), 1)
                a, b, c = (indexed[seed, name] for name in ("base", "learned", "radix"))
                self.assertEqual(int(b["sum_bytes"]), int(a["sum_bytes"]) + int(a["writes"]))
                self.assertEqual(b["sum_bytes"], c["sum_bytes"])
                self.assertEqual(int(b["model_bytes"]), 1)
                self.assertEqual(int(c["transfer_errors"]) - int(b["transfer_errors"]),
                                 int(b["transfer_repairs_vs_radix"]) - int(b["transfer_harms_vs_radix"]))
            self.assertEqual(archive["paired"], paired([
                float(indexed[i, "learned"]["transfer"]) - float(indexed[i, "radix"]["transfer"])
                for i in seeds]))
            self.assertEqual(load(split + "_witnesses")["case_days"],
                             archive["policies"]["full"]["writes"])
