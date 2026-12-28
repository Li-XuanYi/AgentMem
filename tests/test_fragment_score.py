"""Synthetic checks only. No LongMemEval questions or rankings are read."""
import json
import unittest
from unittest.mock import patch

try:
    import numpy
    import sklearn
except ImportError:
    raise unittest.SkipTest("fragment scoring requires numpy and scikit-learn")

from experiments.fragment_index import score


def synthetic_data():
    """Match the recorded split counts while generating every turn from scratch."""
    raw, predictions = [], {}
    counts = [1] * 107 + [2] * 184 + [3] * 26 + [4] * 12 + [5] * 3 + [6] * 2
    for i in range(500):
        dev = i % 5 == 0
        side = i // 5 if dev else i - i // 5 - 1
        abstain = side < (6 if dev else 24)
        index = side - (15 if dev else 66)
        qid = f"q{i:03}" + ("_abs" if abstain else "")
        n = 0 if index < 0 else 1 if dev else counts[index]
        size = 47 + int(index < 177)
        sessions, ids = [], []
        for j in range(size):
            text = f"example {i} turn {j}"
            # Seven test questions share evidence, as do 57 old dev examples.
            if j == 0 and 0 <= index < (57 if dev else 7):
                text = "shared evidence"
            if j == size - 1:
                text = "shared background"
            ids.append(f"answer_{j}" if j < max(1, n) else f"other_{j}")
            sessions.append([{"role": "user", "content": text, "has_answer": j < n}])
        raw.append({"question_id": qid, "question_type": "many" if n > 1 else "one",
                    "question": "synthetic", "haystack_dates": [""] * size,
                    "haystack_session_ids": ids, "haystack_sessions": sessions})
        predictions[qid] = {m: [0, 1, 2, 3, 4] for m in score.REQUIRED}
        predictions[qid]["first_last"] = [4, 3, 2, 1, 0]
        if not dev and 0 <= index < 8:
            predictions[qid]["minilm"] = [1, 2, 3, 4, 5]
        if not dev and index == 8:
            predictions[qid]["w1"] = [1, 2, 3, 4, 5]
    return predictions, raw[::-1]


class FragmentScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictions, cls.raw = synthetic_data()

    def test_reject_missing_extra_or_duplicate_questions(self):
        qid = self.raw[0]["question_id"]
        missing = dict(self.predictions)
        del missing[qid]
        for bad in (missing, {**self.predictions, "extra": self.predictions[qid]}):
            with self.assertRaisesRegex(ValueError, "question IDs"):
                score.evaluate(bad, self.raw)
        with self.assertRaisesRegex(ValueError, "unique"):
            score.evaluate(self.predictions, [self.raw[1], *self.raw[1:]])

    def test_validate_even_excluded_rows(self):
        qid = self.raw[-1]["question_id"]
        self.assertIn("_abs", qid)
        ranks = self.predictions[qid]
        for order in ([0, 1, 2, 3], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 3],
                      [0, 1, 2, 3, -1], [0, 1, 2, 3, 48], [False, 1, 2, 3, 4],
                      [0.0, 1, 2, 3, 4]):
            bad = {**self.predictions, qid: {**ranks, "half": order}}
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "positions"):
                score.evaluate(bad, self.raw)
        with self.assertRaisesRegex(ValueError, "Missing required"):
            score.evaluate({**self.predictions, qid: {}}, self.raw)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            score.evaluate({**self.predictions, qid: {**ranks, "extra": ranks["w3"]}}, self.raw)

    def test_reject_wrong_split_and_wrong_scorer_before_loading(self):
        # Turn an old no-user-evidence question into an eligible question.
        item = next(r for r in self.raw if r["question_id"] == "q030")
        with patch.dict(item["haystack_sessions"][0][0], has_answer=True):
            with self.assertRaisesRegex(ValueError, "split"):
                score.evaluate(self.predictions, self.raw)
        with patch.object(score.benchmark, "digest", return_value="unexpected"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                score.evaluate(self.predictions, self.raw)

    def test_holm_step_down_and_ceiling(self):
        family = [{"p": p} for p in (0.7, 0.01, 1.0, 0.011)]
        score._holm(family)
        self.assertEqual([pair["holm_p"] for pair in family], [1, 0.04, 1, 0.04])

    def test_holm_families_do_not_pool_primary_and_mechanism(self):
        # Equal p values distinguish the 2 and 8 comparison families from
        # separate four-comparison groups or a single ten-comparison group.
        with patch.object(score.benchmark, "paired", side_effect=lambda *args: {"p": 0.01}):
            report = score._comparisons([], {}, score.REQUIRED, [])
        for method, controls in score.CONTROLS.items():
            self.assertEqual(report["primary"][method]["holm_p"], 0.02)
            for control in controls:
                self.assertEqual(report["mechanism"][method][control]["holm_p"], 0.08)
            self.assertNotIn("holm_p", report["pairs"][method]["bm25"])

    @unittest.skipUnless(score.EVALUATOR.is_file(), "local LongMemEval author scorer absent")
    def test_author_cross_check_rejects_disagreement(self):
        with patch.object(score.benchmark, "metrics", return_value=(1, 1, 0)):
            with self.assertRaisesRegex(AssertionError, "Author metric mismatch"):
                score.evaluate(self.predictions, self.raw)

    @unittest.skipUnless(score.EVALUATOR.is_file(), "local LongMemEval author scorer absent")
    def test_full_synthetic_evaluation(self):
        report = score.evaluate(self.predictions, self.raw)
        json.dumps(report, sort_keys=True, allow_nan=False)
        self.assertEqual(report["native_evaluations"], 419 * len(score.REQUIRED))
        for key, count in (("test", 334), ("official", 419), ("multi", 227),
                           ("official_multi", 227)):
            metrics = report[key]["w3"]
            self.assertEqual(metrics["n"], count)
            self.assertEqual(metrics["correct"], count - 2)
            self.assertEqual(metrics["any"], 1)
            self.assertAlmostEqual(metrics["ndcg"], 1)
        self.assertEqual(report["by_type"]["test"]["one"]["w3"]["n"], 107)
        self.assertAlmostEqual(report["by_type"]["test"]["one"]["first_last"]["ndcg"],
                               1 / numpy.log2(5))
        self.assertEqual(report["by_type"]["official"]["one"]["w3"]["n"], 192)
        self.assertEqual(report["cluster_diagnostics"]["all_sessions"],
                         {"clusters": 1, "largest": 334, "two_sided_p_lower_bound": 1})
        w1 = report["primary"]["w1"]
        self.assertEqual((w1["clusters"], w1["gain"], w1["loss"]), (328, 8, 1))
        self.assertAlmostEqual(w1["delta"], 7 / 334)
        self.assertEqual(w1["p"], 0.75)  # absolute signed totals of (+7, +1, -1)
        self.assertEqual(report["primary"]["w3"]["p"], 0.5)
        self.assertEqual(w1["holm_p"], 1)
        self.assertEqual(len(w1["ci95"]), 2)
        for method, controls in score.CONTROLS.items():
            self.assertEqual(set(report["mechanism"][method]), set(controls))
            self.assertEqual(set(report["pairs"][method]), score.REQUIRED - {method})
            adjusted = {k for k, v in report["pairs"][method].items() if "holm_p" in v}
            self.assertEqual(adjusted, {"minilm", *controls})
