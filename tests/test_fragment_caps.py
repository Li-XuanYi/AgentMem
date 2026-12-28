"""Synthetic tests for the post hoc read audit. No benchmark files required."""
import unittest
from itertools import permutations
from math import inf

try:
    import numpy
except ImportError:
    raise unittest.SkipTest("fragment scoring requires numpy")

from experiments.decision_memory.retrieval import benchmark
from experiments.fragment_index import read_caps as caps


def example():
    return benchmark.example({
        "question_id": "synthetic", "question": "", "haystack_dates": [""] * 6,
        "haystack_session_ids": ["answer_a", "other", "answer_b", "empty", "short", "extra"],
        "haystack_sessions": [
            [{"role": "user", "content": "汉 ", "has_answer": True},
             {"role": "assistant", "content": "ignored"},
             {"role": "user", "content": "a", "has_answer": False}],
            [{"role": "user", "content": "long background"}],
            [{"role": "user", "content": "🙂", "has_answer": True}],
            [], [{"role": "user", "content": "z"}], [],
        ],
    })


class ReadCapsTests(unittest.TestCase):
    def test_utf8_and_exact_boundary(self):
        trace = caps.prefixes(example(), [0, 2, 3, 4, 1])
        self.assertEqual(trace.returned(5), (0, 0))
        self.assertEqual(trace.returned(6), (1, 6))
        self.assertFalse(trace.complete(10))
        self.assertEqual(trace.required, 11)
        self.assertTrue(trace.complete(11))
        self.assertEqual(trace.returned(12), (3, 12))
        self.assertEqual(trace.returned(inf), (5, 30))

    def test_stop_before_large_session(self):
        trace = caps.prefixes(example(), [0, 1, 2, 3, 4])
        self.assertEqual(trace.returned(11), (1, 6))
        self.assertFalse(trace.complete(11))
        self.assertEqual(trace.required, 27)

    def test_empty_and_more_evidence_than_slots(self):
        row = example()
        row.evidence = set(row.ids)
        trace = caps.prefixes(row, [3, 5, 0, 1, 2])
        self.assertEqual(trace.returned(0), (1, 0))
        self.assertEqual(trace.returned(1), (2, 1))
        self.assertFalse(trace.complete(inf))
        self.assertEqual(caps.thresholds([trace]),
                         dict(finite=0, infinite=1, median_finite_bytes=None))

    def test_paired_changes_and_means_include_failures(self):
        row = example()
        early = caps.prefixes(row, [0, 2, 1, 3, 4])
        late = caps.prefixes(row, [1, 0, 2, 3, 4])
        miss = caps.prefixes(row, [1, 0, 3, 4, 5])
        a, b = [early, early, late, miss], [late, miss, miss, early]
        self.assertEqual(caps.paired(a, b, 11),
                         dict(n=4, gain=2, loss=1, net=1, delta=.25, change_vs_unlimited=0))
        self.assertEqual(caps.paired(a, b, 10)["change_vs_unlimited"], -1)
        self.assertEqual(caps.shared_hits(a, b), dict(n=1, fewer=1, equal=0, more=0))
        self.assertEqual(caps.totals(a, 11), dict(n=4, correct=2, all=.5, mean_bytes=5.5,
                                                mean_sessions=1, total_sessions=4))

    def test_all_orders_against_direct_concatenation(self):
        row = example()
        for order in permutations(range(6), 5):
            trace = caps.prefixes(row, order)
            sizes = [len("\n".join(row.docs[i] for i in order[:k]).encode("utf-8"))
                     for k in range(6)]
            for budget in [*range(sizes[-1]+1), inf]:
                count = max(k for k, n in enumerate(sizes) if n <= budget)
                self.assertEqual(trace.returned(budget), (count, sizes[count]))
                self.assertEqual(trace.complete(budget),
                                 row.evidence.issubset(row.ids[i] for i in order[:count]))
