"""Check the response span separately from out-of-sample decision quality."""

from fractions import Fraction as F
from itertools import product
import json
import os
from pathlib import Path
import unittest

from experiments.switches import blinding, check_span, matrix_check, study, timing
from experiments.switches.learn import Machine, Trials, advance, read
from experiments.switches.retail_env import build
from experiments.switches.search import Table, accuracy, difference, order_jobs, run_wire


class SwitchingTests(unittest.TestCase):
    def test_payload_position(self):
        self.assertEqual(timing.capacity(2, (1, 1), fixed=True), 4)
        self.assertEqual(timing.capacity(2, (0, 0)), 8)
        self.assertEqual(timing.capacity(2, (0, 1)), 8)
        self.assertEqual(timing.capacity(2, (1, 0)), 9)
        self.assertEqual(timing.capacity(2, (1, 1)), 9)
        for k, ports in ((1, (1,)), (2, (2,))):
            with self.assertRaises(ValueError):
                timing.capacity(k, ports)
        with self.assertRaises(ValueError):
            timing.compile_test(2, (0,), fixed=True)
        with self.assertRaises(ValueError):
            timing.compile_test(2, (0, 0), length=9)

    def test_monomials(self):
        self.assertEqual(timing.verify(), 822)

    def test_mixed_coefficient_in_a_stochastic_matrix(self):
        # This check uses the actual probabilities, independent of the
        # symbolic direction-product check above. Functions can overlap.
        for ports, n, fixed in (((), 2, False), ((1, 1), 4, True),
                                ((0,), 5, False), ((1, 0), 6, False)):
            p = timing.compile_test(2, ports, length=n, fixed=fixed)
            funcs = [lambda x, j=j: F(1 if j == x else -1, j+1) for j in range(n)]
            w = [0, 0, 1, 2, 1, 3][:n]
            expected = F(1)
            for g, x in zip(funcs, w):
                expected *= g(x)
            self.assertEqual(p.extract(w, funcs), expected)
            signs = tuple(1-2*(j % 2) for j in range(n))
            for i in range(p.size):
                vector = [int(j == i) for j in range(p.size)]
                next_row = p.step(vector, [g(1) for g in funcs], signs)
                self.assertEqual(sum(next_row), 1)
                self.assertGreaterEqual(min(next_row), 0)
                for j, mass in enumerate(next_row):
                    if not mass or j//2 == i//2:
                        continue
                    self.assertEqual(j//2, i//2 + 1)
                    self.assertLessEqual(j % 2, ports[i//2])

    def test_optimized_signal_uses_only_valid_rows(self):
        p = timing.compile_test(2, (0,))
        funcs = [lambda x, i=i: int(x == i) for i in range(5)]
        from math import prod
        self.assertEqual(p.scale, F(1, 1024))
        self.assertEqual(prod(p.amplitudes(True)), F(1, 32))
        for options in ({"optimize": True}, {"disjoint": True}):
            self.assertEqual(p.extract(range(5), funcs, **options), 1)
            self.assertEqual(p.extract([0, 1, 2, 3, 0], funcs, **options), 0)
        with self.assertRaises(ValueError):
            p.step([1, 0, 0, 0], [1]*5, [1]*5, disjoint=True)

    def test_two_state_clock_bound(self):
        for n, result in ((2, F(1)), (3, F(2, 3))):
            words = list(check_span._suffixes(n))
            for p in range(1, n+1):
                row = check_span._binary(n, p, words)
                self.assertEqual(F(row["exact"]), result if p == n else 0)

    def test_alternating_sum_with_and_without_payload(self):
        for mode in ("reset", "handoff"):
            program = matrix_check._program(2, 2, mode, 6, 0)
            before, after = matrix_check._alternating_rows(program)
            self.assertTrue(any(before))
            self.assertFalse(any(after))
            self.assertEqual(matrix_check._alternating_rows(program[:4])[1],
                             matrix_check._brute_force(program[:4]))

    def test_synthesized_audit_matches_the_policy_difference(self):
        old = Table(range(2), [(0, 1), (1, 0)], [-1, 0])
        new = Table(range(2), [(1, 1), (0, 1)], [1, -1])
        audit = difference(new, old)
        for w in product(range(2), repeat=4):
            d = run_wire(audit, w)
            self.assertEqual(d, new.run(w)-old.run(w))
            for y in product(range(2), repeat=2):
                actions, total = [], 0
                for s, coin in product((-1, 1), range(4)):
                    a = int(coin < 2+s*d)
                    actions.append(a)
                    total += s*(2*y[a]-1)
                self.assertEqual(sum(actions), 4)
                self.assertEqual(total/8, accuracy(new, [(w, y)])-accuracy(old, [(w, y)]))

    def test_clockless_memory_growth(self):
        result = study.order(0)
        self.assertEqual(result["programs"]["two"]["accuracy"], .5)
        self.assertEqual(result["padded_accuracy"], 1)
        self.assertEqual(result["switch_effect"], .5)
        self.assertAlmostEqual(result["audit"], .5, delta=.05)
        self.assertEqual({r["samples"] for r in result["programs"].values()}, {90112})
        self.assertEqual([x["approved"] for x in result["programs"]["grow"]["audits"]],
                         [False, True])

    def test_trigger_and_byte_reader_round_trip(self):
        machine = Machine(range(4), [((2, 0, 1), -1), ((3, 1, 0), -1)])
        audit = Machine(range(4), machine.edits, contrast=True)
        previous = Machine(range(4), machine.edits[:-1])
        for w, _ in order_jobs():
            self.assertEqual(run_wire(machine, w), machine.run(w))
            self.assertEqual(audit.run(w), machine.run(w)-previous.run(w))
        with self.assertRaises(ValueError):
            Trials(order_jobs(), 0).query(machine, 5)
        with self.assertRaises(ValueError):
            advance(b"\x00\x01\x00\x00", 2)
        self.assertEqual(read(machine.pack()), 0)

    def test_byte_stream_has_no_chunk_side_channel(self):
        frames = [b'{"COLOR": "coral_37"}', b'{"message": "slate"}']
        code, = blinding.tokens([b"SLATE"], 257)
        blob = blinding.encode(257, [(16, code, -1), (0, 0, 1)])
        for step in (1, 3, 40):
            self.assertEqual(blinding.predict(blob, frames, step), -1)
            self.assertEqual(blinding.predict(blob, frames[:1], step), 1)

    @unittest.skipUnless(os.environ.get("AGENTMEM_TAU_RETAIL"), "optional tau-bench tools")
    def test_two_orders_and_hidden_attempts(self):
        rows = build(raw=True)
        self.assertEqual(len(rows), 120)
        data = study.retail(rows, seeds=0)
        self.assertEqual((data["testing"], data["conflict_groups"]), (96, 2))
        self.assertEqual(data["ledger"]["hits"], data["observable_ceiling"])
        self.assertEqual(data["ledger"]["hits"], 88)
        self.assertEqual(data["current_only"]["hits"], 56)
        # No hidden outcome leaked into raw or structured events.
        twins = [r for r in rows if r["task"] == 23 and r["channel"] == "stale"
                 and r["case"].startswith("lost") and r["obs"][2] < 0]
        self.assertEqual(len(twins), 2)
        self.assertEqual(twins[0]["obs"], twins[1]["obs"])
        self.assertEqual(twins[0]["frames"], twins[1]["frames"])
        self.assertNotEqual(twins[0]["rewards"], twins[1]["rewards"])

    def test_exact_integers_preserved_in_public_file(self):
        folder = Path(__file__).resolve().parents[1]/"experiments"/"switches"
        cases = json.loads((folder/"checks.json").read_text(encoding="utf-8"))["triggered"]
        for row in cases["cases"]:
            self.assertEqual(row["denominator"], matrix_check._normalizer(row["T"]))
            self.assertEqual(row["nonzero"], sum(x > 0 for x in row["numerators_by_seed"]))

    def test_public_results_accounting(self):
        folder = Path(__file__).resolve().parents[1]/"experiments"/"switches"
        data = json.loads((folder/"results.json").read_text(encoding="utf-8"))
        cases = data["retail"]
        for entry in cases["runs"]:
            for arm in [entry["coarse"], entry["refined"], *entry["tables"].values()]:
                m = arm["metrics"]
                self.assertEqual(m["hits"], cases["current_only"]["hits"]+m["fixed"]-m["regressed"])
                self.assertLessEqual(arm["bytes"], 512)
                self.assertLessEqual(arm.get("max_test_bytes", 0), 512)
