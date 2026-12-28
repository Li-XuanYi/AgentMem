"""Check interval credit against direct top-k retrieval on tiny banks."""
import unittest
from itertools import combinations, permutations
from math import factorial

try:
    import numpy as np
    from experiments.intervals.credit import Game, weights
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy", "scipy.stats"}:
        raise
    raise unittest.SkipTest(f"Interval credit requires {exc.name}") from exc


def _retrieve(scores, support, k, stored):
    # Break ties by original column, independently of storage order.
    return np.array([
        gold.issubset(sorted(stored, key=lambda j: (-row[j], j))[:k])
        for row, gold in zip(scores, support, strict=True)
    ], dtype=int)


def _games():
    for n in range(1, 6):
        bank = frozenset(range(n))
        subsets = [frozenset(s) for m in range(n + 1) for s in combinations(range(n), m)]
        support = subsets[1:]
        # Vary the ranking across questions, including ties at the cutoff.
        scores = np.array([np.roll([1, 2, 2, -1, 0][:n], i) for i in range(len(support))])
        for k in range(1, n + 1):
            values = {s: _retrieve(scores, support, k, s) for s in subsets}
            yield bank, k, Game.from_scores(scores, support, k), values


class IntervalCreditTest(unittest.TestCase):
    def test_stable_ranking_and_state(self):
        scores = np.array([[2, 2, 2, 2], [1, 4, 2, 3]])
        game = Game.from_scores(scores, [{2}, {0, 1, 3}], k=2)
        np.testing.assert_array_equal(game.required, [[0, 0, 1, 0], [1, 1, 0, 1]])
        np.testing.assert_array_equal(game.blockers, [[1, 1, 0, 0], [0, 0, 1, 0]])
        np.testing.assert_array_equal(game.room, [1, -1])
        np.testing.assert_array_equal(game.state([3, 2]), [[0, 2], [-1, 2]])
        with self.assertRaisesRegex(ValueError, "empty support"):
            Game.from_scores(scores, [{2}, set()])
        for m in (-1, 4):
            with self.assertRaisesRegex(ValueError, "invalid background size"):
                game.marginals(m)

    def test_values_and_fixed_size_credit(self):
        for bank, k, game, values in _games():
            n = len(bank)
            for stored, answer in values.items():
                with self.subTest(n=n, k=k, stored=stored):
                    np.testing.assert_array_equal(game.value(sorted(stored, reverse=True)), answer)
            for m in range(n):
                with self.subTest(n=n, k=k, m=m):
                    changes = np.array([
                        [values[s | {i}] - values[s] for s in values if len(s) == m and i not in s]
                        for i in range(n)
                    ])
                    # Count signs per question before summing to avoid cancellations.
                    gains = (changes > 0).mean(axis=1).T
                    losses = (changes < 0).mean(axis=1).T
                    pos, neg = weights(n, game.required.sum(1), game.blockers.sum(1), game.room, m)
                    np.testing.assert_allclose(pos[:, None] * game.required, gains, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(neg[:, None] * game.blockers, losses, rtol=0, atol=1e-12)
                    expected = gains.sum(0), losses.sum(0)
                    np.testing.assert_allclose(game.marginals(m), expected, rtol=0, atol=1e-12)
                    if m in (0, n - 1):  # Only one possible background.
                        np.testing.assert_array_equal(game.sample(m, trials=1), expected)

    def test_shapley_over_all_insert_orders(self):
        for bank, k, game, values in _games():
            with self.subTest(n=len(bank), k=k):
                counts = np.zeros((2, len(bank)))
                for order in permutations(bank):
                    stored = frozenset()
                    for i in order:
                        delta = values[stored | {i}] - values[stored]
                        counts[:, i] += [(delta > 0).sum(), (delta < 0).sum()]
                        stored = stored | {i}
                expected = counts / factorial(len(bank))
                np.testing.assert_allclose(game.shapley(), expected, rtol=0, atol=1e-12)

    def test_exchanges_by_reranking_each_edit(self):
        rescues = damages = 0
        for bank, k, game, values in _games():
            for s, base in values.items():
                stored = sorted(s, reverse=True)
                incoming = sorted(bank - s, reverse=True)
                with self.subTest(n=len(bank), k=k, stored=stored):
                    add, drop, interaction, rescue, damage = game.exchanges(stored, incoming)
                    plus = [values[s | {i}] - base for i in incoming]
                    minus = [values[s - {j}] - base for j in stored]
                    np.testing.assert_array_equal(add, [v.sum() for v in plus])
                    np.testing.assert_array_equal(drop, [v.sum() for v in minus])
                    for matrix in (interaction, rescue, damage):
                        self.assertEqual(matrix.shape, (len(incoming), len(stored)))
                    for a, i in enumerate(incoming):
                        for b, j in enumerate(stored):
                            joint = values[(s - {j}) | {i}] - base
                            self.assertEqual(add[a] + drop[b] + interaction[a, b], joint.sum())
                            fixed = (joint == 1) & (plus[a] == 0) & (minus[b] == 0)
                            harmed = (joint == -1) & (plus[a] == -1) & (minus[b] == -1)
                            self.assertEqual(rescue[a, b], fixed.sum())
                            self.assertEqual(damage[a, b], harmed.sum())
                            rescues += fixed.sum()
                            damages += harmed.sum()
        self.assertGreater(rescues, 0)
        self.assertGreater(damages, 0)

    def test_disjoint_profitable_swaps_can_fail_together(self):
        scores = np.array([[4, 3, 2, 1, 0], [3, 1, 0, 2, 4], [1, 3, 0, 4, 2]])
        support = [{2}, {0, 4}, {1, 3}]
        game = Game.from_scores(scores, support, k=2)
        add, drop, interaction, _, _ = game.exchanges([3, 4, 2], [0, 1])
        changes = add[:, None] + drop[None, :] + interaction
        self.assertEqual((changes[0, 0], changes[1, 1]), (1, 1))
        for stored, expected in (([2, 3, 4], 1), ([2, 0, 4], 2), ([2, 3, 1], 2), ([2, 0, 1], 0)):
            direct = _retrieve(scores, support, 2, stored)
            self.assertEqual(direct.sum(), expected)
            np.testing.assert_array_equal(game.value(stored), direct)
