"""Independent action-by-action checks on small decks and short horizons."""

import unittest
from fractions import Fraction
from functools import cache

from experiments.commitment.exact import solve


def step_oracle(n, *, defer=False):
    """Return finite-horizon scores in units of 1/(2n), without grouping ranks.

    The active first card is excluded from both the unseen and held counts.
    A successful pair earns four units, a failed turn costs two, and starting
    on a previously collected card costs one unit and uses a single step.
    """
    def add(counts, i, amount):
        return counts[:i] + (counts[i] + amount,) + counts[i + 1:]

    @cache
    def score(unseen, held, active, left):
        unknown = sum(unseen)
        remaining = unknown + sum(held) + int(active is not None)
        if left == 0 or remaining == 0:
            return Fraction(0)

        def flip(i, after_unseen, after_held):
            if active is None:
                return score(after_unseen, after_held, i, left - 1)
            if active == i:
                return 4 + score(after_unseen, after_held, None, left - 1)
            back = add(add(after_held, i, 1), active, 1)
            return -2 + score(after_unseen, back, None, left - 1)

        def draw():
            return sum(
                count * flip(i, add(unseen, i, -1), held)
                for i, count in enumerate(unseen) if count
            ) / unknown

        def recall(i):
            return flip(i, unseen, add(held, i, -1))

        if defer:
            if active is not None and held[active]:
                return recall(active)
            if unknown:
                return draw()
            return recall(next(i for i, count in enumerate(held) if count))

        choices = [recall(i) for i, count in enumerate(held) if count]
        if unknown:
            choices.append(draw())
        if active is not None:
            # Repeating the active index or selecting a collected card.
            choices.append(-2 + score(unseen, add(held, active, 1), None, left - 1))
        elif remaining < n:
            choices.append(-1 + score(unseen, held, None, left - 1))
        return max(choices)

    return score


class TestCommitmentExact(unittest.TestCase):
    def test_small_decks(self):
        decks = ((2,), (4,), (2, 2), (4, 2), (2, 2, 2), (4, 4), (4, 2, 2), (4, 4, 2))
        for deck in decks:
            with self.subTest(deck=deck):
                n = sum(deck)
                best = solve(deck)
                self.assertEqual(best.value, solve(deck, policy="defer").value)
                self.assertEqual(best.strict_improvements_over_defer, 0)
                self.assertEqual(best.compared_states, best.nonterminal_states)
                self.assertGreaterEqual(best.compared_first_flip_branches, best.compared_states)
                score = step_oracle(n)(deck, (0,) * len(deck), None, 2 * n)
                self.assertEqual(score, 2 * n - 2 * best.value)
        self.assertEqual(solve((4, 4, 2)).value, Fraction(94, 45))

    def test_collect_one_pair_then_defer(self):
        cases = (
            # known AAB, unseen AAB
            ((2, 1), (2, 1), Fraction(0), Fraction(1, 3)),
            # known AAC, unseen AABBC
            ((2, 0, 1), (2, 2, 1), Fraction(3, 5), Fraction(13, 15)),
            # known AA, unseen AABB
            ((2, 0), (2, 2), Fraction(1, 2), Fraction(2, 3)),
        )
        for held, unseen, delayed, early in cases:
            with self.subTest(held=held, unseen=unseen):
                n = sum(held) + sum(unseen)
                after = (held[0] - 2,) + held[1:]
                self.assertEqual(solve(unseen, held, policy="defer").value, delayed)
                self.assertEqual(solve(unseen, after, policy="defer").value, early)
                self.assertLess(delayed, early)
                optimal = step_oracle(n)
                fixed = step_oracle(n, defer=True)
                for evaluate in (fixed, optimal):
                    self.assertEqual(evaluate(unseen, held, None, 2 * n), 2 * n - 2 * delayed)
                    # Force just one AA pair. All subsequent choices use evaluate.
                    forced_score = 4 + evaluate(unseen, after, None, 2 * n - 2)
                    self.assertEqual(forced_score, 2 * n - 2 * early)

    def test_odd_unseen_and_cutoff(self):
        score = step_oracle(6)
        # Four cards already collected. A lone final first flip has zero cost.
        self.assertEqual(score((1, 0), (1, 0), None, 1), 0)
        self.assertEqual(score((1, 0), (1, 0), None, 2), 4)
        self.assertEqual(score((1, 0), (0, 0), 0, 1), 4)
        self.assertEqual(score((0, 0), (2, 0), None, 2), 4)
        self.assertEqual(score((0, 0), (1, 2), 0, 0), 0)
        self.assertEqual(score((1, 2), (0, 0), 0, 1), 0)
        self.assertEqual(solve((1, 0), (1, 2)).value, 0)
        self.assertEqual(solve((0, 0), (2, 4)).value, 0)

    def test_cutoff_accounting_including_single_step_waste(self):
        # Enumerate a superset of feasible counts at the last step. An odd
        # number of single-step wastes leaves a final unscored first flip.
        for n in (2, 4, 6, 8, 52):
            for matched in range(n // 2 + 1):
                for failed in range(n - matched + 1):
                    for stray in (0, 1):
                        wasted = 2 * n - 2 * (matched + failed) - stray
                        if wasted < 0:
                            continue
                        pairs_left = n // 2 - matched
                        ticks = 4 * matched - 2 * failed - wasted
                        self.assertEqual(wasted % 2, stray)
                        self.assertEqual(2 * n - ticks, 4 * pairs_left + 2 * failed + wasted)
                        self.assertGreaterEqual(2 * n - ticks, 2 * (failed + pairs_left))

    def test_capacity_and_eager_cleanup(self):
        deck = (4, 4, 2)
        capped = solve(deck, policy="capped", capacity=3)
        self.assertLessEqual(solve(deck).value, capped.value)
        self.assertLessEqual(capped.value, solve(deck, policy="eager").value)
        self.assertEqual(solve(deck, policy="overflow", capacity=3).value, 0)
        self.assertEqual(solve((2, 2), policy="overflow", capacity=1).value, Fraction(2, 3))
        self.assertEqual(solve((2, 2), (2, 0), policy="eager").value, Fraction(2, 3))
        with self.assertRaises(ValueError):
            solve(deck, policy="capped", capacity=2)


if __name__ == "__main__":
    unittest.main()
