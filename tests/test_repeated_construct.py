"""Replay the saved lower bounds without using the optimizer's surrogate."""
import json
import unittest
from importlib.util import find_spec
from pathlib import Path

from experiments.obligations import expert, game
from experiments.obligations.core import indices


def replay(rows, blocks, program):
    winners = set()
    for b, initial in zip(blocks, program["codes"], strict=True):
        for i in indices(b):
            code = initial
            pending = rows[i].copy()
            for layer in program["layers"]:
                action, *targets = layer[code]
                if action not in pending:
                    break
                code = targets[pending.pop(action)]
            else:
                if not pending:
                    winners.add(i)
    return winners


class Construct(unittest.TestCase):
    def test_archived_controllers(self):
        path = Path(__file__).resolve().parents[1] / "experiments/repeated/results/construct.json"
        data = json.loads(path.read_text(encoding="utf8"))
        for name, source, protected in (("optimum", expert, 102), ("registered", game, 95)):
            rows, _, _, _, blocks = game.cut(source.baseline()[1], 7)
            result = data[name]
            self.assertEqual(len(rows), protected)
            program = result["program"]
            self.assertTrue(all(0 <= code < 8 for code in program["codes"]))
            self.assertEqual(len(program["layers"]), 7)
            for layer in program["layers"]:
                self.assertEqual(len(layer), 8)
                for a, x, y, z in layer:
                    self.assertIn(a, range(16))
                    self.assertTrue(all(0 <= c < 8 for c in (x, y, z)))
            self.assertTrue(all(r[1:] == [0, 0, 0] for r in program["layers"][-1]))
            wins = len(replay(rows, blocks, program))
            self.assertEqual(wins, result["wins"])
            self.assertGreaterEqual(wins, result["before_repair"])

    @unittest.skipUnless(find_spec("numpy"), "fitting uses the studies extra")
    def test_small_search_respects_indistinguishable_histories(self):
        from experiments.repeated.construct import Search

        rows = [{0: 0, 1: 0}, {0: 0, 2: 0}]
        blocks = [3]
        result = Search(rows, blocks, 2).search(sweeps=3, repairs=5)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(len(replay(rows, blocks, result["program"])), 1)

    @unittest.skipUnless(find_spec("numpy"), "fitting uses the studies extra")
    def test_repair_uses_the_observed_clue(self):
        import numpy as np
        from experiments.repeated.construct import Search

        rows = [{0: 0, 1: 1}, {0: 2, 2: 1}]
        solver = Search(rows, [3], 2)
        solver.program[1, :, 0] = [1, 2]
        codes, layers = solver.proposal(1, np.array([True, False]),
                                         np.random.default_rng(7), np.zeros(2, bool))
        program = dict(codes=codes.tolist(), layers=layers.tolist())
        self.assertEqual(replay(rows, [3], program), {0, 1})
