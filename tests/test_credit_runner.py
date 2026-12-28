"""Synthetic checks only. The real datasets are never accessed by these tests."""

from itertools import product
import unittest

from experiments.credit_tests.catch_run.metrics import assess, exact_p, holm, pair_groups
from experiments.credit_tests.catch_run.runner import bm25_pack, event_text, keyed, pack


def reference(side="variant_1"):
    return dict(pair_id="p", variant_id=side, cluster_id="x", family="f",
                horizon_tokens=42, evidence_set_arity=1, expected_state='{"sign":"positive"}',
                expected_action="up")


PROBE = dict(question="What sign?", action_choices=["up", "down"],
             state_legend='{"sign":{"positive":"positive","negative":"negative"}}',
             output_contract='{"state_schema":{"sign":["positive","negative"]}}')
GOOD = dict(action="up", state={"sign": "positive"}, decision="act", rationale="Above zero.")


class ScoringChecks(unittest.TestCase):
    def test_native_outcomes(self):
        def score(**change):
            return assess(PROBE, reference(), {"output": {**GOOD, **change}})

        self.assertTrue(score()["success"])
        self.assertTrue(score(action="down")["mapping_error"])
        self.assertFalse(score(state={"sign": "negative"})["success"])
        for change in (dict(rationale=" "), dict(state={}), dict(action="right"), dict(extra=1),
                       dict(state={"sign": None}), dict(decision="abstain")):
            self.assertFalse(score(**change)["valid"])
        result = score(action=None, decision="abstain", state={"sign": None})
        self.assertTrue(result["abstain"])
        self.assertFalse(result["success"])
        for pred in (None, dict(status="executor_error", output=GOOD), dict(output="{")):
            self.assertFalse(assess(PROBE, reference(), pred)["success"])

    def test_pair_integrity(self):
        with self.assertRaises(ValueError):
            keyed([dict(case_id="a"), dict(case_id="a")])
        with self.assertRaises(ValueError):
            pair_groups(dict(a=reference(), b=reference()))
        self.assertEqual(pair_groups(dict(a=reference(), b=reference("variant_2"))),
                         {"p": ["a", "b"]})

    def test_sign_flip_and_holm(self):
        for effects in ([0, 0], [3, -1, -1, 0], [1, 2, 3, 2]):
            target = abs(sum(effects))
            exact = sum(abs(sum(x * y for x, y in zip(effects, signs))) >= target
                        for signs in product((-1, 1), repeat=len(effects))) / 2 ** len(effects)
            self.assertEqual(exact_p(effects), exact)
        self.assertEqual(holm({"a": .01, "b": .012, "c": 1}), {"a": .03, "b": .03, "c": 1})

    def test_suffix_stops_but_ranking_skips(self):
        parts = ["x", "too long", "y"]
        self.assertEqual(pack(parts, [2, 1, 0], len, True, limit=4), ([2], 1))
        self.assertEqual(pack(parts, [2, 1, 0], len, limit=4), ([0, 2], 4))
        self.assertEqual(bm25_pack(parts, [2, 1, 0], len, 4), ([0, 2], 4))

    def test_joined_token_boundaries(self):
        try:
            import os
            from pathlib import Path
            if not list(Path(os.environ["TIKTOKEN_CACHE_DIR"]).glob("fb374d419*")):
                self.skipTest("offline tokenizer cache absent")
            from experiments.credit_tests.catch_run.runner import count
            count("test")
        except (ImportError, KeyError):
            self.skipTest("optional offline tokenizer absent")
        parts = [event_text(dict(content=value, event_id="id", role="user", sequence_index=i))
                 for i, value in enumerate(("ASCII.", "结束\n\n", "x!", "[]", "\t", "[", " :"))]
        for order in ([4, 1, 5, 6, 0, 3, 2], [0, 6, 5, 4, 3, 2, 1]):
            for limit in range(24, 110):
                ids = []
                for i in order:
                    candidate = sorted(ids + [i])
                    if count("\n\n".join(parts[j] for j in candidate)) <= limit:
                        ids = candidate
                self.assertEqual(bm25_pack(parts, order, count, limit)[0], ids)
