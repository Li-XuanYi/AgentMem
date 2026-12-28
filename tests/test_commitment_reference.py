"""Exercise the full-recall controllers using only the last revealed rank."""

import unittest
from fractions import Fraction
from itertools import combinations

from experiments.commitment.forward import expected_failures
from experiments.commitment.reference import Full


def play(agent, deck):
    remaining = set(range(52))
    obs, reward = (13,) * 52, None
    actions = []
    misses = 0
    while remaining:
        index = agent.act(obs, reward)
        assert index in remaining and len(actions) < 104
        actions.append(index)
        obs = (13,) * index + (deck[index],) + (13,) * (51 - index)
        reward = 0
        if len(actions) % 2 == 0:
            first = actions[-2]
            assert first != index
            if deck[first] == deck[index]:
                remaining.difference_update((first, index))
                reward = 1
            else:
                misses += 1
                reward = -1
    return misses, actions


class TestReference(unittest.TestCase):
    def test_two_rank_permutations(self):
        # Padding with adjacent pairs of other ranks adds no mismatches.
        tail = [r for r in range(2, 13) for _ in range(4)]
        for mode in ("eager", "defer", "cap13"):
            agent = Full(mode)
            total = 0
            for ones in combinations(range(8), 4):
                deck = [int(i in ones) for i in range(8)] + tail
                total += play(agent, deck)[0]
            self.assertEqual(Fraction(total, 70), expected_failures(mode, 2))

    def test_peak_before_and_after_cash(self):
        deck = list(range(13)) + [0, 0, 0] + [r for r in range(1, 13) for _ in range(3)]
        agent = Full("cap13")
        _, actions = play(agent, deck)
        self.assertEqual(actions[:16], list(range(14)) + [0, 13])
        self.assertEqual((agent.peak_held, agent.peak_clean), (14, 12))
        play(agent, sorted(deck))
        self.assertEqual((agent.peak_held, agent.peak_clean), (1, 0))

    def test_safe_pairs_before_cap(self):
        for prefix, pair in (([0, 1, 2, 0, 3, 0], [0, 3]), ([0, 0, 1, 0, 2, 0], [3, 5])):
            tail = [r for r in range(13) for _ in range(4 - prefix.count(r))]
            _, actions = play(Full("cap13"), prefix + tail)
            self.assertEqual(actions[:8], list(range(6)) + pair)
