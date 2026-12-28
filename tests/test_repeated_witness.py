"""Replay saved positive certificates and recheck negatives without PySAT or POPGym."""
import json
import unittest
from itertools import combinations
from pathlib import Path

from experiments.obligations import expert, game, reference
from experiments.obligations.core import indices
from experiments.repeated import witness
from experiments.repeated.audit import execute


class WitnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(witness.__file__).parent / "results/witness.json"
        cls.records = json.loads(path.read_text(encoding="utf8"))
        cls.data = {"expert": expert.baseline(), "game": game.baseline()}

    def test_four_histories(self):
        # Literal table from paper/repeated.md, with a,b,c numbered 0,1,2.
        rows = [{0: 0, 2: 0}, {0: 1, 1: 0}, {1: 0, 2: 1}, {0: 0, 2: 0}]
        blocks = {i: 1 << i for i in range(4)}
        theory = witness.four_rows(rows, list(blocks), blocks, list(blocks))
        self.assertEqual([x["fitting_choices"] for x in theory["checks"]], [0, 2, 2, 1])
        for label, (_, paths) in self.data.items():
            rows, _, worlds, names, blocks = game.cut(paths, 12)
            sample = self.records[label]["12"]["four_only"]
            ids = sample["worlds"]
            by_world = {i: blocks[names.index(paths[i][1][:12])] for i in ids}
            for i in ids:
                self.assertEqual(by_world[i], 1 << worlds.index(i))
            result = witness.four_rows(rows, worlds, by_world, ids)
            self.assertEqual([x["fitting_choices"] for x in result["checks"]], [0, 2, 2, 1])
            self.assertEqual(json.loads(json.dumps(result["rows"])), sample["rows"])

    def test_projected_obstruction(self):
        for label, (_, paths) in self.data.items():
            entry = self.records[label]["11"]
            rows, _, worlds, names, blocks = game.cut(paths, 11)
            subset = {}
            for ids in entry["projection"]:
                m = blocks[names.index(paths[ids[0]][1][:11])]
                self.assertEqual(ids, [worlds[i] for i in indices(m)])
                subset[ids[0]] = m
            ties = entry["joint"]["world_ties"]
            self.assertEqual(ties, witness.CASES[label]["ties"])
            counts = witness.enumerate_partitions(rows, witness.merge(subset, ties), 6, 6)
            self.assertGreater(counts["first_choices"], 0)
            self.assertEqual(counts["fitting_choices"], 0)
            for key in ("partitions", "first_choices", "candidate_rules"):
                self.assertEqual(counts[key], entry["independent"][key])

    def test_full_population_and_each_deletion(self):
        for label, (policy, paths) in self.data.items():
            for depth, k in ((11, 6), (12, 5)):
                entry = self.records[label][str(depth)]
                rows, _, worlds, names, blocks = game.cut(paths, depth)
                clique = entry["first_lower_clique"]
                self.assertEqual(len(clique), k)
                by_world = {i: blocks[names.index(paths[i][1][:depth])] for i in clique}
                for i, j in combinations(clique, 2):
                    self.assertFalse(reference.feasible(tuple(
                        rows[q] for q in indices(by_world[i] | by_world[j]))))
                if depth == 11:
                    ties = entry["joint"]["world_ties"]
                    trials = entry["delete_one"] + [entry["extra_middle"]]
                    self.assertEqual([t["world_ties"] for t in trials],
                                     [ties[:i] + ties[i+1:] for i in range(len(ties))] + [ties])
                    self.assertEqual([t["width"] for t in trials], [6] * len(ties) + [7])
                else:
                    trials = [entry["full"]]
                    self.assertEqual(trials[0]["width"], 5)
                for trial in trials:
                    program = trial["program"]
                    codes = dict(zip(names, program["codes"], strict=True))
                    self.assertEqual(set(codes.values()), set(range(k)))
                    for i, j in trial["world_ties"]:
                        self.assertEqual(codes[paths[i][1][:depth]], codes[paths[j][1][:depth]])
                    episodes = execute(policy, paths, depth, program, trial["width"])
                    self.assertEqual([i for i, e in enumerate(episodes) if e[2]], worlds)
                    if trial["width"] == 7:
                        middle = set()
                        for i in worlds:
                            code = codes[paths[i][1][:depth]]
                            a, *succ = program["layers"][0][code]
                            middle.add(succ[game.SAFE[i][a]])
                        self.assertEqual(middle, set(range(7)))
                        self.assertTrue(all(max(row[1:]) < 5 for row in program["layers"][1]))
