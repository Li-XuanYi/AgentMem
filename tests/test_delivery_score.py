"""Synthetic rankings and labels only, including the fixed-cohort checks."""
import json
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
    import sklearn
except ImportError:
    raise unittest.SkipTest("delivery scoring requires numpy, scipy and scikit-learn")

from experiments.delivery_credit import score


CONTROLS = {"d1": ["pair", "plain"], "d2": ["single"]}
METHODS = sorted((*score.BASES, *score.BRANCHES, "pair", "plain", "single"))
AUTHORS = score.RUNNER.is_file() and score.previous.EVALUATOR.is_file()


def ranking():
    return {m: [0, 1, 2, 3, 4] for m in METHODS}


def synthetic_lme():
    """Match historical session counts, with an extra positive turn in one session."""
    raw, packets, predictions = [], [], []
    counts = [1] * 107 + [2] * 184 + [3] * 26 + [4] * 12 + [5] * 3 + [6] * 2
    for i in reversed(range(500)):  # input order differs from split order
        dev = i % 5 == 0
        side = i // 5 if dev else i - i // 5 - 1
        abstain = side < (6 if dev else 24)
        pos = side - (15 if dev else 66)
        qid = f"q{i:03}" + ("_abs" if abstain else "")
        n = 0 if pos < 0 else 1 if dev else counts[pos]
        size = 47 + int(pos < 177)
        sessions, ids, docs, lengths = [], [], [], []
        for j in range(size):
            text = f"turn {i} {j}"
            if j == 0 and 0 <= pos < (57 if dev else 7):
                text = "shared EVIDENCE" if i % 2 else "  shared   evidence "
            ids.append(f"answer_{j}" if j < max(1, n) else f"other_{j}")
            session = [dict(role="user", content=text, has_answer=j < n)]
            docs.append(text)
            if j == 0 and pos == 9 and not dev:
                session.extend([dict(role="assistant", content="ignored"),
                                dict(role="user", content="second", has_answer=True)])
                docs.append("second")
            sessions.append(session)
            lengths.append(2 if len(session) == 3 else 1)
        raw.append(dict(question_id=qid, question="synthetic", haystack_dates=[""] * size,
                        haystack_session_ids=ids, haystack_sessions=sessions))
        packets.append(dict(docs=docs, queries=["synthetic"], lengths=lengths))
        ranks = ranking()
        if not dev and 0 <= pos < 8:
            ranks["cross"] = [1, 2, 3, 4, 5]
        if not dev and pos == 8:
            ranks["d1"] = [1, 2, 3, 4, 5]
        predictions.append(ranks)
    return raw, packets, predictions


def synthetic_beam():
    refs, packets, predictions = [], [], []
    counts = iter([1]*102 + [2]*131 + [3]*25 + [4]*15 + [5]*31 + [8]*18 + [9]*31 + [16])
    for i in range(20):
        docs = ["test text " + "x" * (i + j % 5) for j in range(286 + (i < 12))]
        queries = [f"question {i}.{j}" for j in range(20)]
        evidence = [None if j < 2 + (i < 6) else list(range(next(counts))) for j in range(20)]
        refs.append(dict(docs=[[s] for s in docs], queries=queries, evidence=evidence))
        packets.append(dict(docs=docs, queries=queries, lengths=[1] * len(docs)))
        for gold in evidence:
            row = ranking()
            if gold is None:
                row["d1"] = [9, 10, 11, 12, 13]
            predictions.append(row)
    return refs, packets, predictions


class DeliveryScoreTests(unittest.TestCase):
    def test_utf8_prefix_lf_exact_boundary_and_first_block(self):
        docs = ["汉" * 341, "", "x" * 4000, "x", "y"]
        packet = dict(docs=docs, queries=["q"], lengths=[5])
        sizes, cv = score._check_packet(packet, docs, [5], ["q"])
        row = score._Question(0, 0, {0, 1}, sizes, cv)
        values = score._score(row, [0, 1, 2, 3, 4], None)
        self.assertEqual(values[:4], [1, 1, 1, len("\n".join(docs).encode())])
        self.assertEqual(values[4:10], [1, 1024, 1, 1024, 1, 1024])
        self.assertEqual(values[10:], [1, values[3]])
        blocked = score._score(row, [2, 0, 1, 3, 4], None)
        self.assertEqual(blocked[4:10], [0, 0, 0, 0, 0, 4000])
        row.gold = {3}
        self.assertEqual(score._score(row, [0, 1, 2, 3, 4], None)[8:10], [0, 1024])

    def test_validate_every_method_and_position_before_filtering(self):
        packet = dict(docs=["x"] * 6, queries=["q", "unscored"], lengths=[6])
        for order in ([0, 1], [1, 2, 3, 4, 5, 0], [-1, 2, 3, 4, 5], [6, 2, 3, 4, 5],
                      [1, 2, 3, 4, 1], [True, 2, 3, 4, 5], [1.0, 2, 3, 4, 5]):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "positions"):
                score._validate([packet], [ranking(), dict(ranking(), cross=order)], CONTROLS)
        bad = ranking()
        del bad["single"]
        for rows in ([ranking()], [ranking(), bad], [ranking(), dict(ranking(), extra=range(5))]):
            with self.assertRaises(ValueError):
                score._validate([packet], rows, CONTROLS)

    @unittest.skipUnless(AUTHORS, "local author scripts absent")
    def test_native_index_and_independent_checks(self):
        index, native = score._authors()
        session = [dict(role="user", content="a", has_answer=False),
                   dict(role="assistant", content="ignore"),
                   dict(role="user", content="b", has_answer=True)]
        item = dict(haystack_sessions=[session], haystack_session_ids=["answer_x"],
                    haystack_dates=[""], question="q", question_id="example")
        packet = dict(docs=["a", "b"], lengths=[2], queries=["q"])
        row = score._turns(item, packet, 0, True, index)
        self.assertEqual(row.ids, ["noans_x_1", "answer_x_3"])
        self.assertEqual(row.gold, {1})
        extra = [dict(role="user", content="distractor", has_answer=False)]
        dup = dict(item, haystack_sessions=[session, extra, extra],
                   haystack_dates=[""] * 3, haystack_session_ids=["answer_x", "y", "y"])
        enlarged = dict(packet, docs=packet["docs"] + ["distractor"]*2, lengths=[2, 1, 1])
        kept = score._turns(dup, enlarged, 0, True, index)
        self.assertEqual(kept.ids[2:], ["y_1", "y_1"])
        self.assertEqual(kept.gold, {1})
        repeated = dict(item, haystack_sessions=[session]*2,
                        haystack_dates=[""] * 2, haystack_session_ids=["answer_x"]*2)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            score._turns(repeated, dict(packet, docs=packet["docs"]*2, lengths=[2]*2),
                         0, True, index)
        for change in (dict(lengths=[1, 1]), dict(queries=["r"]), dict(docs=["b", "a"])):
            with self.assertRaisesRegex(ValueError, "Packet"):
                score._turns(item, {**packet, **change}, 0, True, index)
        with patch.dict(item, haystack_session_ids=["other"]):
            with self.assertRaisesRegex(ValueError, "labels"):
                score._turns(item, packet, 0, True, index)
        row = score._Question(0, 0, {4}, [1] * 6, 0, ids=list("abcdef"))
        self.assertAlmostEqual(score._score(row, range(5), native)[2], 1 / np.log2(5))
        with self.assertRaisesRegex(AssertionError, "metric mismatch"):
            score._score(row, range(5), lambda *a, **k: (1, 1, 1))

    def test_holm_families_are_separate(self):
        report = dict(split="lme")
        with patch.object(score.benchmark, "paired", side_effect=lambda *a: {"p": 0.01}):
            score._compare(report, METHODS, np.zeros((2, len(METHODS), 12)), [0, 1], CONTROLS)
        for method, names in CONTROLS.items():
            self.assertEqual(report["primary"][method]["holm_p"], 0.02)
            for name in names:
                self.assertEqual(report["mechanism"][method][name]["holm_p"], 0.03)
            self.assertNotIn("holm_p", report["pairs"][method]["bm25"])
            self.assertNotIn("holm_p", report["budget_pairs"]["4096"][method]["cross"])

    @unittest.skipUnless(AUTHORS, "local author scripts absent")
    def test_synthetic_lme(self):
        raw, packets, predictions = synthetic_lme()
        with patch.object(score.data, "read", return_value=raw):
            report = score.evaluate("lme", packets, predictions, CONTROLS)
        output = json.dumps(report, allow_nan=False, sort_keys=True)
        self.assertNotIn("synthetic", output)
        self.assertEqual(report["native_evaluations"], 419 * len(METHODS))
        self.assertEqual(report["test"]["d2"]["n"], 334)
        self.assertEqual(report["test"]["d2"]["correct"], 332)
        self.assertEqual(report["official"]["d2"]["correct"], 417)
        self.assertEqual(report["subsets"]["test"]["multi"]["d2"]["n"], 228)
        self.assertEqual(report["subsets"]["test"]["over_three"]["d2"]["n"], 17)
        self.assertEqual(report["subsets"]["test"]["at_most_five"]["d2"]["n"], 332)
        pair = report["primary"]["d1"]
        self.assertEqual((pair["clusters"], pair["gain"], pair["loss"]), (328, 8, 1))
        self.assertAlmostEqual(pair["delta"], 7 / 334)
        self.assertEqual(pair["p"], 0.75)
        self.assertEqual(len(pair["ci95"]), 2)

    def test_synthetic_beam(self):
        refs, packets, predictions = synthetic_beam()
        with patch.object(score, "BEAM_REFS") as cache, patch.object(
                score.beam_data, "load", return_value=refs) as loader:
            cache.is_file.return_value = False
            report = score.evaluate("beam", packets, predictions, CONTROLS)
            loader.assert_called_once_with(annotate=True, unit="message")
            cache.is_file.return_value = True
            with patch.object(score.data, "read", return_value=refs):
                refs[0]["evidence"][3] = [0, 0]
                with self.assertRaisesRegex(ValueError, "references"):
                    score._beam(packets)
        output = json.dumps(report, allow_nan=False, sort_keys=True)
        self.assertNotIn("question 0.0", output)
        self.assertNotIn("primary", report)
        self.assertNotIn("mechanism", report)
        self.assertEqual(report["questions"], 400)
        self.assertEqual(report["test"]["d1"]["n"], 354)
        self.assertEqual(report["test"]["d1"]["correct"], 304)
        self.assertEqual(report["audit"]["test"]["over_five"], 50)
        self.assertEqual(report["pairs"]["d1"]["cross"]["clusters"], 20)
        groups = report["subsets"]["test"]
        self.assertEqual(groups["low_cv"]["d1"]["n"] + groups["high_cv"]["d1"]["n"], 354)
