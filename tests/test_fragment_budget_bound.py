"""Compare the byte bound with every concrete ranking on small cut tables."""
from itertools import product
from math import inf
import unittest

from experiments.fragment_index.budget_bound import budget_bound
from experiments.fragment_index.limits import limits


def exhaustive(scores, base, gold, sizes, cap, k):
    best = None
    always = True
    for cuts in product(*(range(len(row)) for row in scores)):
        order = sorted(range(len(scores)), key=lambda i: (-scores[i][cuts[i]], i))
        prefix = []
        for i in order[:k]:
            if len(b"\n".join(bytes(sizes[j]) for j in [*prefix, i])) > cap:
                break
            prefix.append(i)
        if gold.issubset(prefix):
            cost = sum(i != j for i, j in zip(cuts, base))
            best = cost if best is None else min(best, cost)
        else:
            always = False
    return best, always


class FragmentBudgetBoundTests(unittest.TestCase):
    def test_binary_tables(self):
        sizes = [0, 4, 1]
        for scores in product(list(product(range(2), repeat=2)), repeat=3):
            for base in product(range(2), repeat=3):
                for mask in range(1, 8):
                    gold = {i for i in range(3) if mask & (1 << i)}
                    for k, cap in ((2, 0), (2, 5), (3, 6), (2, inf)):
                        args = scores, base, gold, sizes, cap, k
                        result = budget_bound(*args)
                        actual = result["min_edits"], result["always"]
                        self.assertEqual(actual, exhaustive(*args), args)
                        if cap == inf:
                            old = limits(scores, base, gold, k)
                            self.assertEqual(actual, (old["min_edits"], old["always"]))

    def test_promote_and_remove_largest_movable(self):
        # The first blocker cannot move. Moving the smaller one is insufficient.
        scores = [[9], [7, 0], [6, 0], [1, 4], [3], [5]]
        args = scores, [0] * 6, {3, 5}, [3, 1, 8, 2, 2, 1]
        result = budget_bound(*args, 10)
        self.assertEqual(result, dict(min_edits=2, always=False, failure=None))
        for k in (3, 4, 5, 7):
            for cap in (*range(24), inf):
                result = budget_bound(*args, cap, k)
                self.assertEqual((result["min_edits"], result["always"]),
                                 exhaustive(*args, cap, k))

    def test_failure_partition_and_exact_fit(self):
        args = [[1], [1], [1]], [0, 0, 0], {1, 2}, [5, 1, 2]
        for k, cap, reason in ((1, 3, "both"), (1, 4, "count_only"),
                               (3, 3, "bytes_only"), (3, 9, "ranking")):
            self.assertEqual(budget_bound(*args, cap, k),
                             dict(min_edits=None, always=False, failure=reason))
        self.assertEqual(budget_bound(*args, 10), dict(min_edits=0, always=True, failure=None))

    def test_invalid_inputs(self):
        for changes in (dict(cap=-1), dict(k=-1), dict(gold=set()), dict(gold={1}),
                        dict(base=[1]), dict(sizes=[]), dict(sizes=[-1]), dict(scores=[[inf]])):
            args = dict(scores=[[0]], base=[0], gold={0}, sizes=[1], cap=1)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                budget_bound(**(args | changes))
