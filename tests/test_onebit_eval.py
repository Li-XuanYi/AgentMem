import json
import unittest
from unittest.mock import patch

try:
    import numpy as np
    from experiments.delivery_credit.score import _Question
    from experiments.onebit import evaluate as ev
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy"}:
        raise
    raise unittest.SkipTest(f"One-bit studies require {exc.name}") from exc


class OneBitEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.pool = np.tile(np.arange(10), (3, 1))
        self.methods = dict(cross=self.pool[:, :5], A=self.pool[:, 1:6], B=self.pool[:, :5])

    def test_paired_conversations(self):
        folds = [dict(methods=dict(A=dict(recall=1.), B=dict(recall=float(i < 8)),
                                   cross=dict(recall=0.))) for i in range(10)]
        result = ev._primary(folds)
        self.assertEqual(result["A"]["ci95"], [1., 1.])
        self.assertEqual(result["A"]["flip_p"], 2 / 1024)
        self.assertEqual(result["A"]["holm_p"], 4 / 1024)
        self.assertEqual(result["B"]["holm_p"], 2 / 256)
        self.assertEqual(ev.compare(folds, "B", "A")["losses"], 2)

    def test_source_weighting_and_oracle(self):
        names = [f"D{i}" for i in range(10)]
        docs = ["中"] + ["x"] * 9
        packets = [dict(docs=docs, queries=["q"] * n) for n in (1, 2)]
        rows = [(names, [names[j] for j in gold], gold)
                for gold in ({5}, {0, 1}, set(range(6)))]

        def scorer(evidence, context):
            return sum(x in context for x in evidence) / len(evidence)

        with patch.object(ev, "original", return_value=[rows[:1], rows[1:]]), \
                patch.object(ev, "native_recall", return_value=scorer):
            report = ev._locomo(self.methods, self.pool, packets)
        json.dumps(report, allow_nan=False)
        a = report["methods"]["A"]
        self.assertAlmostEqual(report["primary"]["A"]["delta"], 0.375)
        self.assertAlmostEqual(a["micro"] - report["methods"]["cross"]["micro"], 1 / 6)
        self.assertEqual((a["gain"], a["loss"], a["bytes_mean"]), (1, 1, 9))
        self.assertEqual(report["methods"]["cross"]["bytes_mean"], 11)
        oracle = report["strata"]["3+"]["pool"]
        self.assertEqual((oracle["correct"], oracle["micro"]), (0, 5 / 6))

    def test_target_uses_original_positions(self):
        rows = [_Question(2, 2, {5}, [1] * 10, 0.), _Question(0, 0, {0}, [2] * 10, 0., False)]
        self.methods["A"] = self.methods["A"].copy()
        self.methods["A"][0] = self.methods["cross"][0]
        with patch.object(ev, "_lme", return_value=(rows, None)):
            report = ev._longmem(self.methods, self.pool, [])
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["test"]["A"]["gain"], 1)
        self.assertEqual(report["official"]["A"]["correct"], 2)
        self.assertEqual(report["official"]["A"]["bytes_total"], 23)

    def test_reject_duplicate_or_out_of_pool(self):
        packets = [dict(docs=["x"] * 11, queries=["q"] * 3)]
        ev._validate(self.methods, self.pool, packets)
        for replacement in (1, 10, -1):
            self.methods["A"] = self.methods["A"].copy()
            self.methods["A"][0, 4] = replacement
            with self.assertRaises(ValueError):
                ev._validate(self.methods, self.pool, packets)
