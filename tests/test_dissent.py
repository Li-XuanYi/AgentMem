import itertools
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from experiments.dissent import audit, bench, layers, order, revision, study, transfer
from experiments.dissent.learner import Cell, Pool, certificate


def saved(name):
    path = Path(study.__file__).with_name(name+".json")
    return json.loads(path.read_text("utf8"))


class CreditTests(unittest.TestCase):
    def test_words_split_and_rejoin_without_replay(self):
        p = Pool(3, 6)
        for i, a in enumerate([0, 0, 0, 0, 1, 2]):
            p.start(i, a)
        p.event(0, {"a", "b"})
        self.assertEqual(len(p.groups), 1)
        p.event(1, {"a"})
        self.assertEqual(len(p.groups), 2)
        p.event(1, {"b"})
        self.assertEqual(len(p.groups), 1)
        p.event(2, {"a"})
        p.event(3, {"b"})
        p = Pool.resume(3, 6, p.snapshot()[0])
        for slot in (0, 1, 2, 3):
            p.receive(slot, 0)
        self.assertEqual(p.groups, {Cell(6): {"a", "b"}})
        p.event(4, {"a"})
        p.event(5, {"b"})
        p.receive(4, 1)
        p.receive(5, 1)
        self.assertEqual(p.program(), {"a": 1, "b": 2})
        with self.assertRaises(ValueError):
            p.receive(5, 0)

    def test_shortest_directional_separation(self):
        cells = [Cell(0)]+[Cell(s, p) for s in range(1, 4) for p in range(4)]
        for actions in itertools.product(range(2), repeat=2):
            outcomes = list(itertools.product(range(2), repeat=2))
            masks = {s: [audit.complete(s, actions, y) for y in outcomes] for s in cells}
            for a, b in itertools.combinations_with_replacement(cells, 2):
                proof = certificate(a, b, actions)
                if masks[a] == masks[b]:
                    self.assertIsNone(proof)
                    self.assertEqual(a, b)
                    continue
                cost, side, label, observed = proof
                self.assertEqual(cost, len(observed))
                for y, x, z in zip(outcomes, masks[a], masks[b]):
                    if all(y[i] == v for i, v in observed):
                        self.assertTrue((x, z)[side] & (1 << label))
                        self.assertFalse((z, x)[side] & (1 << label))
                for pattern in itertools.product((0, 1, None), repeat=2):
                    if 2-pattern.count(None) >= cost:
                        continue
                    idx = [i for i, y in enumerate(outcomes)
                           if all(u is None or u == v for u, v in zip(pattern, y))]
                    for left, right in ((a, b), (b, a)):
                        for l in range(2):
                            self.assertFalse(all((masks[left][i] >> l & 1) and
                                                 not (masks[right][i] >> l & 1) for i in idx))

    def test_depth_and_feedback_code(self):
        self.assertEqual(audit.exact_check()["exhaustive"], 2048)
        for k in range(2, 7):
            rows = [[int(i == j) for j in range(k)] for i in range(k)]
            for d in range(1, 9):
                self.assertEqual(audit.code_capacity(rows, d), audit.capacity(k, d))
        self.assertEqual(audit.code_capacity(list(itertools.product(range(2), repeat=4)), 4),
                         15)

    def test_quiet_and_busy_checkpoints(self):
        for slots in (1, 10, 73):
            p = Pool(9, slots)
            for i in range(slots):
                p.start(i, i % 9)
                p.event(i, {str(i), "repeat"})
            buf, _ = p.snapshot()
            p2 = Pool.resume(9, slots, buf)
            self.assertEqual(p.groups, p2.groups)
            self.assertEqual(p.actions, p2.actions)

    def test_resets_recover_hidden_update(self):
        world = order.World(11, 3, 3)
        hist, dead = order.collect(world, Random(1011), 4000)
        self.assertEqual(dead, 12)
        m, waves, unused = order.induce(hist, 3)
        self.assertEqual((len(waves), unused), (3, 0))
        self.assertEqual(layers.equivalence(world, m), {"pairs": 48, "counterexample": None})
        self.assertEqual(layers.falsify(world, m)["counts"]["supported"], 15)
        self.assertEqual(layers.stress(world, m, 411, 4, 8192)["learner"], 4)

    def test_reproduce_layers(self):
        self.assertEqual(json.loads(json.dumps(layers.run())), saved("layers"))

    def test_frozen_trials(self):
        self.assertEqual(saved("results")["training"]["correct_attempts"], 51)
        for split in bench.SPLITS:
            r = saved("results")["scores"][split]
            for policy in r["policies"].values():
                self.assertEqual(policy["correct"]+policy["repairs"]-policy["losses"],
                                 r["policies"]["cells"]["correct"])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"attempts"
            bench.freeze(path, {"v": 1})
            with self.assertRaises(ValueError):
                bench.freeze(path, {"v": 2})

    @unittest.skipUnless(os.environ.get("AGENTMEM_PATCH"), "optional MemPatch data absent")
    def test_public_data(self):
        root = Path(os.environ["AGENTMEM_PATCH"])
        with TemporaryDirectory() as folder:
            out = Path(folder)
            self.assertEqual(study.run(root, out), saved("results"))
            self.assertEqual(transfer.measure(root, out), saved("transfer"))
            self.assertEqual(revision.run(root, out), saved("revision"))
