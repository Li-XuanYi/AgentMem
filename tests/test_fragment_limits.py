"""Check the per-question bounds against direct ranking of every cut vector."""

from itertools import product
import unittest

from experiments.fragment_index.limits import limits


def exhaustive(scores, base, gold, k):
    edits = []
    always = True
    for cuts in product(*(range(len(row)) for row in scores)):
        order = sorted(range(len(scores)), key=lambda i: (-scores[i][cuts[i]], i))
        if gold.issubset(order[:k]):
            edits.append({i for i, cut in enumerate(cuts) if cut != base[i]})
        else:
            always = False
    return {
        "min_edits": min(map(len, edits), default=None),
        "always": always,
        "promote_only": any(changed <= gold for changed in edits),
        "suppress_only": any(changed.isdisjoint(gold) for changed in edits),
    }


class FragmentLimitsTests(unittest.TestCase):
    def test_ties_and_unreachable_cases(self):
        scores = [[1], [1, 1], [1]]
        base = [0, 1, 0]
        self.assertEqual(
            limits(scores, base, {0, 1}, 2),
            dict(min_edits=0, always=True, promote_only=True, suppress_only=True),
        )
        for gold in ({0, 2}, {0, 1, 2}):
            self.assertEqual(
                limits(scores, base, gold, 2),
                dict(min_edits=None, always=False, promote_only=False, suppress_only=False),
            )

    def test_both_sides_required_with_default_k(self):
        scores = [[0, 2], [4], [3, 1], [3], [3], [3], [1]]
        base = [0] * len(scores)
        self.assertEqual(
            limits(scores, base, {0, 1}),
            dict(min_edits=2, always=False, promote_only=False, suppress_only=False),
        )

    def test_all_binary_tables(self):
        # All 3-session, 2-cut binary score tables, including constant rows.
        for scores in product(list(product((0, 1), repeat=2)), repeat=3):
            for base in product(range(2), repeat=3):
                for mask in range(1, 8):
                    gold = {i for i in range(3) if mask & (1 << i)}
                    for k in range(5):
                        self.assertEqual(
                            limits(scores, base, gold, k),
                            exhaustive(scores, base, gold, k),
                            (scores, base, gold, k),
                        )

    def test_nonuniform_rows_and_multiple_thresholds(self):
        scores = [[-2, 4, 7], [4], [-1, 4], [5, 0], [2, 1, -2], [5, -1]]
        gold = {0, 2, 4}
        for base in product(*(range(len(row)) for row in scores)):
            for k in range(3, 7):
                self.assertEqual(
                    limits(scores, base, gold, k),
                    exhaustive(scores, base, gold, k),
                    (base, k),
                )

    def test_invalid_input(self):
        for args in (
            ([[0]], [0], set(), 1),
            ([[0]], [0], {-1}, 1),
            ([[0]], [0], {1}, 1),
            ([[0]], [], {0}, 1),
            ([[]], [0], {0}, 1),
            ([[0]], [-1], {0}, 1),
            ([[0]], [1], {0}, 1),
            ([[0, float("nan")]], [0], {0}, 1),
            ([[0]], [0], {0}, -1),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                limits(*args)
