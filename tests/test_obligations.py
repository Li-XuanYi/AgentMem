"""Stress the handoff criterion and replay the archived worker tables."""
from itertools import combinations, product
from pathlib import Path
import json
import unittest

from experiments.obligations import expert, game, reference
from experiments.obligations.core import Oracle, indices, obstruction
from experiments.obligations.deploy import rollout
from experiments.obligations.pack import limited


class Handoff(unittest.TestCase):
    def test_exact_midpoint_replay(self):
        from experiments.obligations.replay_bound import audit
        self.assertEqual(audit(), (46, 61))

    def test_against_conditional_planner(self):
        rows = [{i: a for i, a in enumerate(pattern) if a >= 0}
                for pattern in product((-1, 0, 1), repeat=3)]
        oracle = Oracle(rows)
        for size in range(5):
            for choice in combinations(range(len(rows)), size):
                mask = sum(1 << i for i in choice)
                ok = reference.feasible(tuple(rows[t] for t in choice))
                self.assertEqual(oracle.possible(mask), ok)
                if not ok:
                    subset = oracle.failure(mask)
                    self.assertEqual(subset & mask, subset)
                    self.assertEqual(oracle.split(subset), (None, None))

    def test_tight_arity(self):
        for n in range(3, 13):
            rows = [{j: int((j+1) % n == i) for j in range(n) if j != i}
                    for i in range(n)]
            oracle = Oracle(rows)
            everything = (1 << n) - 1
            self.assertFalse(oracle.possible(everything))
            self.assertEqual(obstruction(oracle, [1 << i for i in range(n)]), tuple(range(n)))
            for i in range(n):
                self.assertTrue(oracle.possible(everything ^ (1 << i)))

    def test_figure(self):
        rows, scripts, worlds, names, blocks = game.cut(game.baseline()[1], 7)
        o = Oracle(rows, scripts)
        chosen = [blocks[i] for i in (0, 9, 17)]
        self.assertEqual([game.BOARDS[worlds[next(indices(m))]] for m in chosen],
                         [(14, 15), (11, 12), (7, 13)])
        self.assertEqual(obstruction(o, chosen), (0, 1, 2))
        self.assertTrue(o.possible(sum(chosen), "next"))
        self.assertEqual(set.intersection(*(set(rows[i]) for i in indices(sum(chosen)))), {4, 9})
        for mask in chosen:
            self.assertEqual(mask.bit_count(), 1)
            self.assertTrue(o.possible(sum(chosen) ^ mask))

    def test_linked_histories(self):
        oracle = Oracle([{0: 0}, {1: 0}, {0: 1}])
        self.assertEqual(obstruction(oracle, [3, 4]), (0,))
        groups, mapping = limited(oracle, [3, 4], "adaptive", 2)
        self.assertLessEqual(len(groups), 2)
        self.assertEqual((groups[mapping[0]] & 3).bit_count(), 1)

    def test_witnesses(self):
        path = Path(__file__).resolve().parents[1] / "experiments/obligations/results"
        machines = json.loads((path / "machines.json").read_text("utf8"))
        proofs = json.loads((path / "proofs.json").read_text("utf8"))
        for label, planner in (("registered", game.baseline), ("optimum", expert.baseline)):
            m = machines[label]
            program = (bytes.fromhex(m["writer"]),
                       (bytes.fromhex(m["roots"]), bytes.fromhex(m["worker"])))
            self.assertLessEqual(len(program[1][0]), 16)
            paths = planner()[1]
            for safe, (moves, history) in zip(game.SAFE, paths, strict=True):
                actions, _, won = rollout(program, safe)
                self.assertEqual(actions[:7], moves[:7])
                self.assertEqual(won, len(history) == 14)
            for record in proofs[label]["depths"]:
                rows, scripts, _, _, blocks = game.cut(paths, record["depth"])
                oracle = Oracle(rows, scripts)
                for kind in ("adaptive", "fixed"):
                    stats = record[kind]
                    self.assertEqual(stats["low"], stats["high"])
                    self.assertEqual(len(set(stats["colors"])), stats["high"])
                    colors = list(zip(stats["colors"], blocks, strict=True))
                    for j in set(stats["colors"]):
                        self.assertTrue(oracle.possible(sum(b for c, b in colors if c == j), kind))

    def test_sat_if_available(self):
        try:
            import pysat.solvers
        except ImportError:
            self.skipTest("PySAT not installed")
        from experiments.obligations.compiler import solve
        rows, _, _, _, blocks = game.cut(expert.baseline()[1], 3)
        oracle = Oracle(rows)
        for mode, expected in (("pairs", 3), ("next", 3), ("adaptive", 4)):
            _, _, stats = solve(oracle, blocks, mode)
            self.assertEqual((stats["low"], stats["high"]), (expected, expected))
