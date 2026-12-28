import json
import unittest
from unittest.mock import patch

try:
    from experiments.intervals import evaluate as ev
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy"}:
        raise
    raise unittest.SkipTest(f"Interval evaluation requires {exc.name}") from exc


def _recall(evidence, context):
    return sum(turn in context for turn in evidence) / len(evidence)


class IntervalEvaluationTest(unittest.TestCase):
    def setUp(self):
        names = [f"D1:{j + 1}" for j in range(7)]

        def row(*ids):
            return names, [names[j] for j in ids], set(ids)

        # Unequal conversation sizes separate question and conversation means.
        self.groups = [[row(5)] for _ in range(9)]
        self.groups.append([row(0), row(5, 5, 5, 5, 5, 6), row(*range(6))] * 506)
        self.predictions = {m: [list(range(5)) for _ in range(1527)]
                            for m in ("cite", "C", "other")}
        self.predictions["A"] = [list(range(1, 6)) for _ in range(1527)]
        self.stores = {m: [list(range(7)) for _ in self.groups] for m in self.predictions}
        self.stores["A"][-1].remove(0)
        self.stores["cite"][-1].remove(6)

    def test_native_recall_and_failure_partition(self):
        with patch.object(ev.native, "original", return_value=self.groups), \
                patch.object(ev.native, "native_recall", return_value=_recall):
            report = ev.evaluate(self.predictions, self.stores)
        json.dumps(report, allow_nan=False)
        a = report["methods"]["A"]
        self.assertEqual((a["correct"], a["gain"], a["loss"]), (9, 9, 506))
        self.assertEqual((a["not_stored"], a["not_read"], a["over5"]), (506, 506, 506))
        self.assertAlmostEqual(a["macro_all"], .9)
        self.assertAlmostEqual(a["micro_all"], 9 / 1527)
        self.assertAlmostEqual(a["macro_recall"], (9 + 5 / 9) / 10)
        self.assertAlmostEqual(a["micro_recall"], (9 + 506 * 5 / 3) / 1527)
        last = report["folds"][-1]["methods"]
        self.assertEqual(last["cite"]["not_stored"], 506)
        self.assertEqual(last["other"]["not_read"], 506)
        self.assertEqual(last["A"]["retained"], 6)
        self.assertAlmostEqual(report["primary"]["A"]["delta"], .9 - 1 / 30)
        self.assertEqual(report["primary"]["C"]["ci95"], [0., 0.])
        for stats in report["methods"].values():
            self.assertEqual(stats["correct"] + stats["not_read"] + stats["not_stored"]
                             + stats["over5"], report["n"])

    def test_exact_paired_test_and_holm(self):
        folds = [dict(methods=dict(A=dict(all=1.), C=dict(all=float(i < 8)),
                                   cite=dict(all=0.))) for i in range(10)]
        result = ev._primary(folds)
        self.assertEqual(result["A"]["ci95"], [1., 1.])
        self.assertEqual(result["A"]["flip_p"], 2 / 1024)
        self.assertEqual(result["A"]["holm_p"], 4 / 1024)
        self.assertEqual(result["C"]["holm_p"], 2 / 256)
        self.assertEqual(result["C"]["ties"], 2)
        self.assertEqual(ev.compare(folds, "C", "A")["losses"], 2)
        self.assertEqual(ev.compare(folds, "C", "cite")["ci95"], [.5, 1.])

    def test_reject_invalid_or_unstored_reads_even_for_controls(self):
        def reject():
            with self.assertRaises(ValueError):
                ev._validate(self.predictions, self.stores, self.groups)

        for bad in (-1, 7, 1, 0.0, False):
            with self.subTest(position=bad):
                for data in (self.predictions, self.stores):
                    data["other"][0][0] = bad
                    reject()
                    data["other"][0][0] = 0
        self.stores["other"][-1].remove(0)
        reject()
        self.stores["other"][-1].append(0)
        self.predictions["other"][-1].pop()
        reject()
        self.predictions["other"].pop()
        reject()
        del self.predictions["other"]
        reject()

    def test_author_mismatch(self):
        with patch.object(ev.native, "original", return_value=self.groups), \
                patch.object(ev.native, "native_recall", return_value=lambda *_: 1), \
                self.assertRaises(AssertionError):
            ev.evaluate(self.predictions, self.stores)
