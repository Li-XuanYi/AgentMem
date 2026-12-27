import sqlite3
import unittest
from itertools import chain

from experiments.faults.sqlite_task import decide, stepper


class SQLiteTaskTest(unittest.TestCase):
    def test_deferred_repair_and_isolated_episodes(self):
        missing = [(2, 7, 1)]
        self.assertEqual(decide([]), 1)
        self.assertEqual(decide(missing), 0)
        self.assertEqual(decide(missing + [(0, 1), (0, 1)]), 1)
        self.assertEqual(decide(missing), 0)
        self.assertEqual(decide(missing + [(3, 7)]), 1)
        self.assertEqual(decide(missing + [(2, 8, 1), (3, 7)]), 0)

    def test_upsert_and_insert_ignore_choose_opposite_writes(self):
        for op, expected in [(2, 1), (7, 0)]:
            prefix = [(0, 1), (0, 2)]
            writes = [(op, 7, 1), (op, 7, 2)]
            suffix = [(1, 1)]
            self.assertEqual(decide(prefix + writes + suffix), expected)
            self.assertEqual(decide(prefix + writes[::-1] + suffix), 1 - expected)

    def test_savepoint_pair_under_renaming(self):
        # Same opcode sequence, event counts, first and last writes.
        for a, b, u in [(1, 2, 7), (2**100, -19, 0), (0, 1, -2**120)]:
            prefix = [(0, a), (0, b), (2, u, b)]
            middle = [(2, u, a), (4,), (2, u, b)]
            suffix = [(2, u, b), (5,), (6,), (1, a)]
            self.assertEqual(decide(prefix + middle + suffix), 0)
            self.assertEqual(decide(prefix + middle[::-1] + suffix), 1)

    def test_same_name_nesting_and_repeated_rollback(self):
        # The outer mark remembers parent 1, the inner one remembers 2.
        prefix = [(0, 1), (0, 2), (2, 7, 1), (4,), (2, 7, 2), (4,)]
        inner = prefix + [(2, 7, 3), (5,), (3, 7), (5,)]
        self.assertEqual(decide(inner + [(1, 1)]), 1)
        self.assertEqual(decide(inner + [(1, 2)]), 0)
        outer = inner + [(6,), (5,)]
        self.assertEqual(decide(outer + [(1, 1)]), 0)
        self.assertEqual(decide(outer + [(1, 2)]), 1)

    def test_inner_release_can_be_undone_and_is_not_a_commit(self):
        prefix = [(4,), (4,), (2, 7, 1), (6,)]
        self.assertEqual(decide(prefix), 0)
        self.assertEqual(decide(prefix + [(5,)]), 1)
        self.assertEqual(decide(prefix + [(0, 1)]), 1)

    def test_long_gap_with_one_pass_input(self):
        for parent, expected in [(1, 0), (2, 1)]:
            prefix = [(0, 1), (0, 2), (2, 7, parent)]
            gap = ((0, i) for i in range(10, 10010))
            self.assertEqual(decide(chain(prefix, gap, [(1, 1)])), expected)

    def test_commit_is_terminal_even_after_failure(self):
        for expected in (0, 1):
            with stepper() as (step, commit):
                self.assertIsNone(step((2, 7, 1)))
                if expected:
                    step((0, 1))
                self.assertEqual(commit(), expected)
                with self.assertRaises(RuntimeError):
                    step((0, 1))
                with self.assertRaises(RuntimeError):
                    commit()

    def test_bad_events_are_not_negative_labels(self):
        with self.assertRaises(ValueError):
            decide([(-1, 7, 1)])
        with self.assertRaises(sqlite3.ProgrammingError):
            decide([(2, 7)])
        for op in (5, 6):
            with self.assertRaises(sqlite3.OperationalError):
                decide([(op,)])
