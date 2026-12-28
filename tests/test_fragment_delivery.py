import unittest

try:
    import numpy
except ImportError:
    raise unittest.SkipTest("delivery analysis requires numpy")

from experiments.decision_memory.retrieval import benchmark
from experiments.fragment_index import delivery


class DeliveryTest(unittest.TestCase):
    def test_intervening_turns_and_distractors(self):
        def user(s, tag=False):
            return {"role": "user", "content": s, "has_answer": tag}
        sessions = [[user("extra"), user("甲", True), {"role": "assistant", "content": "pad"},
                     user("b"), user("d", True), user("last")], [user("xx")]]
        row = benchmark.example({"question_id": "q", "question": "?", "haystack_sessions": sessions,
                                 "haystack_session_ids": ["answer1", "other"], "haystack_dates": []})
        x = delivery.diagnostic(row, sessions, {"half": [1, 0], "no_local": [0, 1]})
        self.assertEqual(x["span"]["evidence_bytes"], 7)
        self.assertEqual(x["marked"]["evidence_bytes"], 5)
        t = delivery.summarize([x], 5)
        self.assertEqual(t["marked"]["long_now_fits_both"], 1)
        self.assertEqual(t["marked"]["long_now_half"], 0)
        self.assertEqual(t["marked"]["long_now_no_local"], 1)
        self.assertEqual(t["span"]["fits_both"], 0)
        self.assertEqual(delivery.summarize([x], 8)["marked"]["half"], 1)
        with self.assertRaises(ValueError):
            delivery.excerpts(sessions[1])
