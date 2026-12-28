"""Proof obligations and public paired evidence without simulator dependencies."""
from collections import Counter
import csv
import itertools
import json
import unittest

from experiments.errands.progress import Program, decode_stages
from experiments.promises.compact import compile_table
from experiments.promises.failure import compare_all, permutations_pass, witness
from experiments.promises.plans import select
from experiments.promises.run import OUT, TEST
from experiments.promises.replicate import SEEDS
from experiments.promises.storage import SHAPES
from experiments.promises.verify import counterexample, patterns, verify


class Promises(unittest.TestCase):
    def test_same_evidence_different_time(self):
        ball, key, box = ("ball", None), ("key", None), ("box", None)
        blue = ("key", "blue")
        early = Program((3, 12), (ball, key, blue, box))
        late = Program((3, 12), (ball, key, box, blue))
        self.assertEqual(select(early, 15, "promise"), (0, 2, 3))
        self.assertEqual(select(late, 15, "promise"), (0, 1, 2, 3))
        self.assertIsNone(counterexample(early, 15, (0, 2, 3)))
        self.assertIsNotNone(counterexample(late, 15, (0, 2, 3)))

    def test_abstract_instances(self):
        data = json.loads((OUT / "abstract.json").read_bytes())
        for widths in SHAPES:
            counts = Counter()
            for targets in patterns(sum(widths)):
                counts.update(verify(Program(decode_stages(widths), targets)))
            self.assertEqual(dict(counts), data["+".join(map(str, widths))])
            self.assertEqual(counts["tight_both"], counts["tasks"])

    def test_completion_is_not_a_dispatch(self):
        for outputs, expected in [({1: 0, 2: 0}, 1), ({1: 0, 2: 1}, 2)]:
            table = compile_table(1, (0,), outputs, {(1, 0): 2, (2, 0): 0})
            self.assertEqual(len(table["actions"]), expected)
            self.assertEqual(table["lower"], expected)
        self.assertEqual(compile_table(0, (), {}, {})["blocks"], [])

    def test_all_three_state_binary_machines(self):
        # A one-state table requires identical reachable outputs. If exactly
        # two different outputs are live, a two-state table must group by
        # output. Those groups work iff every column has a unique live output.
        for values in itertools.product(range(4), repeat=6):
            delta = dict(zip(itertools.product((1, 2, 3), (0, 1)), values))
            live = {1}
            for _ in range(2):
                live |= {delta[s, x] for s in live for x in (0, 1)} - {0}
            for bits in itertools.product((0, 1), repeat=3):
                heads = dict(enumerate(bits, 1))
                labels = {heads[s] for s in live}
                conflict = any(len({heads[delta[s, x]] for s in live
                                    if heads[s] == y and delta[s, x]}) > 1
                               for x in (0, 1) for y in labels)
                expected = 3 if conflict else len(labels)
                table = compile_table(1, (0, 1), heads, delta)
                self.assertEqual(len(table["actions"]), expected)

    def test_paired_reports(self):
        for seeds, name in ((TEST, "original"), (SEEDS, "replication")):
            report = json.loads((OUT / f"{name}.json").read_bytes())
            with (OUT / f"{name}.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["seed"]) for r in rows], list(seeds))
            for k, effect in report["comparisons"].items():
                diffs = [float(r["promise_reward"]) - float(r[k+"_reward"]) for r in rows]
                self.assertAlmostEqual(effect["avg_delta"], sum(diffs)/len(rows))
                self.assertEqual(effect["better"], sum(d > 0 for d in diffs))
                self.assertEqual(effect["worse"], sum(d < 0 for d in diffs))
                self.assertEqual(effect["steps_saved"],
                                 sum(int(r[k+"_steps"]) - int(r["promise_steps"]) for r in rows))
            for mode in ("ledger", "promise"):
                totals = report["costs"][mode]["total"]
                self.assertEqual(totals["qbits"], sum(int(r[mode+"_bits"]) for r in rows))
                self.assertEqual(totals["packed"], sum(int(r[mode+"_bytes"]) for r in rows))


    def test_one_order_does_not_license_erasure(self):
        task = Program((1, 6), (("key", None), ("key", "green"), ("door", None)))
        self.assertIsNone(counterexample(task, 7, (1, 2)))
        self.assertFalse(permutations_pass(task, 7, (1, 2)))
        self.assertEqual(witness(task, 7, (1, 2)), (4, 3))
        report = json.loads((OUT / "failures.json").read_bytes())
        self.assertEqual(report["orders"], dict(compare_all()))
        self.assertEqual(Counter(r["category"] for r in report["replays"]),
                         report["failure_counts"])
        for r in report["replays"]:
            last = r["changes"][-1]
            self.assertTrue(last["true_remaining"])
            self.assertFalse(last["assumed_remaining"])
