import unittest
from collections import Counter

from experiments.obligations import expert, game


class ExpertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy, cls.paths = expert.baseline()

    def test_replay_from_public_clues_only(self):
        visited = set()
        self.assertEqual(len(self.paths), 120)
        for row, path in zip(game.SAFE, self.paths, strict=True):
            moves, clues = (), ()
            while len(moves) < 14:
                visited.add(clues)
                action = self.policy[clues]
                self.assertIn(action, range(16))
                self.assertNotIn(action, moves)
                moves += (action,)
                if action not in row:
                    break
                clues += (row[action],)
            self.assertEqual(path, (moves, clues))
        self.assertEqual(visited, set(self.policy))

    def test_attains_independent_two_click_bound(self):
        # First click loses 15 layouts. On clue 1, one mine is adjacent and
        # one is nonadjacent. Even the best second click loses at least three
        # more layouts. Repeating instead forfeits the entire clue-1 branch.
        unavoidable = []
        for first in range(16):
            self.assertEqual(sum(first not in row for row in game.SAFE), 15)
            ones = [row for row in game.SAFE if row.get(first) == 1]
            unavoidable.append(min(sum(second not in row for row in ones)
                                   for second in range(16) if second != first))
        self.assertEqual(min(unavoidable), 3)
        self.assertEqual(self.policy[()], 0)
        lengths = Counter(len(history) for _, history in self.paths)
        self.assertEqual(lengths, {0: 15, 1: 3, 14: 102})
        # Every optimal policy therefore has the same return in 1/14 units.
        self.assertEqual(sum(len(h) - 8 * (len(h) < 14) for _, h in self.paths), 1287)

    def test_cuts_keep_exactly_the_winning_worlds(self):
        winners = [i for i, (_, h) in enumerate(self.paths) if len(h) == 14]
        for depth in range(1, 14):
            rows, scripts, worlds, _, _ = game.cut(self.paths, depth)
            self.assertEqual(worlds, winners)
            for i, row, script in zip(worlds, rows, scripts, strict=True):
                self.assertEqual(script, self.paths[i][0][depth:])
                self.assertEqual(set(row), set(game.SAFE[i]) - set(self.paths[i][0][:depth]))
