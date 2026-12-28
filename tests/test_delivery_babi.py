"""Synthetic checks of the post hoc audit. No benchmark assets required."""

from itertools import product
import unittest
from unittest.mock import patch

from experiments.delivery_credit import babi_check as audit


class BabiAuditTest(unittest.TestCase):
    def test_all_boolean_functions_on_three_events(self):
        subsets = [{i for i in range(3) if mask & 1 << i} for mask in range(8)]
        for table in product((False, True), repeat=8):
            successes = [s for s, ok in zip(subsets, table) if ok]
            minima = [s for s in successes if not any(t < s for t in successes)]
            reversal = any(s < t for s in successes for t in subsets if t not in successes)
            single = any([s for s in subsets if g <= s] == successes for g in subsets[1:])
            kind, flags = audit.classify(3, table)
            expected = dict(full_failure=not table[-1], empty_success=table[0],
                            nonmonotone=reversal, alternatives=len(minima) > 1,
                            single_set=single)
            self.assertEqual(flags, expected)
            self.assertEqual(kind, next(k for k, v in expected.items() if v))

    def test_window_keeps_background_and_timestamps(self):
        events = [audit.state.Event(0, 1, -1, "", 10 * i) for i in range(10)]
        row = {"input": "", "question": "unchanged"}
        seen = []

        def answer(selected, question, active):
            self.assertEqual(question, row["question"])
            self.assertIs(active, audit.state.HAND)
            seen.append([e.offset for e in selected])
            return len(selected)

        def grade(task, original, guess):
            self.assertIs(original, row)
            return guess == 4

        with patch.object(audit.state, "parse", return_value=iter(events)), \
                patch.object(audit.state, "answer", side_effect=answer):
            count, table = audit.truth_table("qa2", row, grade)
        self.assertEqual((count, len(seen), sum(table)), (10, 256, 28))
        self.assertEqual(seen[0], [0, 10])
        self.assertEqual(seen[129], [0, 10, 20, 90])
        self.assertEqual(seen[-1], [e.offset for e in events])

    def test_single_set_always_decodes(self):
        for n in range(1, 7):
            rows = [audit.measure(n, [mask & g == g for mask in range(1 << n)])
                    for g in range(1, 1 << n)]
            result = audit.summarize(rows)["eligible"]
            self.assertEqual(result["actions"], len(rows) * (1 + n * n))
            for key in ("first_exact", "capped_exact", "top5_exact"):
                self.assertEqual(result[key], len(rows))

    def test_first_hit_does_not_imply_correct_at_five(self):
        table = [bool(m & 1) and m.bit_count() != 5 for m in range(64)]
        result = audit.summarize([audit.measure(6, table)])
        self.assertEqual(result["primary"]["nonmonotone"], 1)
        self.assertEqual(result["eligible"]["first_exact"], 1)
        self.assertEqual(result["eligible"]["top5_fp"], 37)
        self.assertEqual(result["eligible"]["top5_exact"], 0)

    def test_alternatives_and_ineligible_cases(self):
        table = [bool(m & 48) for m in range(64)]
        rows = [audit.measure(6, table), audit.measure(0, [True]),
                audit.measure(1, [True, False])]
        report = audit.summarize(rows)
        self.assertEqual(report["eligible"]["questions"], 1)
        self.assertEqual(report["primary"]["full_failure"], 1)
        self.assertEqual(report["primary"]["empty_success"], 1)
        self.assertEqual(report["overlapping"]["empty_success"], 2)
        self.assertEqual(report["by_kind"]["alternatives"]["first_exact"], 0)
        self.assertEqual(report["by_move_size"]["1"]["top5_fn"], 1)
        self.assertEqual(report["by_move_size"]["0"]["top5_exact"], 1)


if __name__ == "__main__":
    unittest.main()
