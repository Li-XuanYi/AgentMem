"""Synthetic pre-probe tests, independent of any benchmark split or tokenizer."""

import unittest

from experiments.credit_tests.catch_policy import select, structure


TABLE = "red; on -> A\nblue; on -> B\nred; off -> C\nblue; off -> D"


def events(*contents):
    return [dict(content=text, event_id=str(i), role="user", sequence_index=i)
            for i, text in enumerate(contents)]


class CreditWriterTests(unittest.TestCase):
    def test_injective_equivalence_across_checkpoints(self):
        stream = events("task", TABLE, "red", "blue", "off", "blue on", "red off")
        self.assertEqual(structure(stream),
                         dict(rows=4, actions=4, edges=4, possible_edges=4))
        for budget in range(len(TABLE), len(TABLE) + 35):
            result = select(stream, ["2", "4", "6"], budget, len)
            self.assertEqual(set(result), {"C1", "coverage", "head_tail", "table_lexical"})
            self.assertEqual(result["C1"], result["coverage"])
            for indices in result.values():
                self.assertEqual(sorted(set(indices)), indices)
                artifact = "\n".join(stream[i]["content"] for i in indices)
                self.assertLessEqual(len(artifact), budget)

    def test_noninjective_mapping_can_remove_edges(self):
        # Only on/off changes the decision. Coverage gives equally strong
        # evidence for red and off the chronological tie-break.
        table = TABLE.replace("-> B", "-> A").replace("-> D", "-> C")
        stream = events(table, "red", "off")
        self.assertEqual(structure(stream),
                         dict(rows=4, actions=2, edges=2, possible_edges=4))
        result = select(stream, ["2"], len(table) + 4, len)
        self.assertEqual(result["C1"], [0, 2])
        self.assertEqual(result["coverage"], [0, 1])

    def test_unique_blocker_has_credit_over_redundant_support(self):
        table = "light red -> A\nlight blue -> B"
        stream = events(table, "light red", "light red", "blue")
        result = select(stream, [], len(table) + 10, len)
        self.assertEqual(result["C1"], [0, 3])
        self.assertEqual(result["table_lexical"], [0, 1])

    def test_eviction_is_irreversible(self):
        stream = events("a", "b", "c", "too long")
        result = select(stream, ["2", "3"], 3, len)
        self.assertEqual(result["head_tail"], [0, 2])
        self.assertTrue(all(ids == [0, 2] for ids in result.values()))
        self.assertEqual(select(stream, ["3"], 3, len)["head_tail"], [0, 1])

    def test_check_exact_join_and_ignore_auxiliary_metadata(self):
        def count(s):
            return len(s) + (2 if "\n" in s and len(s) > 1 else 0)

        stream = events("a", "b", "c")
        result = select(stream, ["2"], 5, count)
        self.assertEqual(result["head_tail"], [0, 2])
        for i, event in enumerate(stream):
            event.update(event_id=str(10 - i), sequence_index=-i, token_count=999)
        self.assertEqual(select(stream, ["8"], 5, count), result)
        self.assertEqual(structure(stream)["rows"], 0)
        with self.assertRaises(ValueError):
            select(stream, ["8", "9"], 5, count)
