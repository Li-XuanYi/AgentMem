from itertools import combinations
import json
from unittest import TestCase, skipUnless
from pathlib import Path
import os

from experiments.receipts.adapter import classify, observe, packet, resume, write
from experiments.receipts.compiler import (
    Trial, compile_program, conflict, shared_rule, toy_rows,
)
from experiments.receipts.example import demo, sample
from experiments.receipts.joint import KEYS, choose, encode, experiment, minimal_success, swaps
from experiments.receipts.diagnose import analyze
from experiments.receipts.replay import run


class ReceiptTests(TestCase):
    def setUp(self):
        self.event = sample()
        self.program = compile_program(toy_rows("PDRU", 1), (0,), cap=3, prefer_reads=True)

    def test_receipt_binding(self):
        event = self.event
        self.assertEqual(observe(event), "U")
        result = {"order_id": "A", "status": "exchange requested", "exchange_items": ["a1"],
                  "exchange_new_items": ["a2"], "exchange_payment_method_id": "card"}
        event["receipt"] = {"call_id": "wrong", "result": result}
        self.assertEqual(observe(event), "U")
        event["receipt"]["call_id"] = "x"
        self.assertEqual(observe(event), "D")
        for k, v in (("order_id", "B"), ("exchange_items", []),
                     ("exchange_new_items", ["a3"]), ("exchange_payment_method_id", "x")):
            self.assertEqual(classify(event["request"], {**result, k: v}), "unknown")
        self.assertEqual(classify(event["request"], "Error"), "unknown")

    def test_no_free_reference_or_candidate(self):
        event = self.event
        payload = write(event, [0, 1, 2], 512, "compiled", self.program)
        memory = json.loads(payload)
        code = memory[2]
        self.assertIsNone(write(event, [code], len(payload) - 1, "compiled", self.program))
        self.assertIsNone(write(event, [], 512, "compiled", self.program))
        memory[0]["order_id"] = "renamed"
        seen = []
        plan, unresolved = resume(packet(memory), "compiled", self.program, seen.append)
        self.assertEqual(seen, ["renamed"])
        self.assertTrue(unresolved)
        self.assertEqual([item["order_id"] for item in plan], ["B"])
        self.assertEqual(demo()["proposed_orders"], ["B"])
        with self.assertRaises(ValueError):
            write({**event, "other": event["request"]}, [0, 1, 2], 512, "compiled", self.program)

    def test_revocation_is_not_observable_from_delivered(self):
        rows = toy_rows("PR", 1)
        self.assertEqual(rows[0].replies, rows[1].replies)
        self.assertIsNone(compile_program(rows, (0,), cap=1))
        mem = write({**self.event, "kind": "withdrawn_before_dispatch"},
                    range(3), 512, "compiled", self.program)
        actions, unresolved = resume(mem, "compiled", self.program, lambda _: self.fail())
        self.assertFalse(unresolved)
        self.assertEqual(actions, [self.event["other"]])

    def test_shared_query_is_stronger_than_pairwise(self):
        rows = [r for r in toy_rows("PD", 2) if r.observed != "DD"]
        for pair in combinations(rows, 2):
            self.assertIsNotNone(shared_rule(pair, (0, 1)))
        self.assertIsNone(shared_rule(rows, (0, 1)))
        self.assertEqual(conflict(rows, (0, 1)), ("DP", "PD", "PP"))
        self.assertIsNone(compile_program(rows, (0, 1), cap=1))

    def test_unresolvable_or_stale(self):
        for mode in ("missing", "stale"):
            self.assertIsNone(compile_program(toy_rows("U", 1, mode), (0,)))
        self.assertIsNone(compile_program(toy_rows("U", 2), (0, 1)))
        code = self.program.encode["U"]
        self.assertIsNone(self.program.resume(code, (), lambda ref: "open"))
        self.assertIsNone(self.program.resume(code, ["A"], lambda ref: "unknown"))
        self.assertIsNone(self.program.resume(code, ["A"]))

    def test_redundancy_and_substitutes(self):
        # Subsets are indexed by their two-bit masks. Keep incomparable choices.
        row = Trial("PP", ("open", "open"), (0, 1, 1, 1))
        self.assertEqual(minimal_success(row).rewards, (0, 1, 1, 0))
        redundant = Trial("DD", ("accepted", "accepted"), (1, 1, 1, 1))
        self.assertEqual(minimal_success(redundant).rewards, (1, 0, 0, 0))

    def test_dual_query_decoding(self):
        rows = [r for r in toy_rows("PDU", 2) if r.observed != "UU"]
        for i in (0, 1):
            self.assertIsNone(compile_program(rows, (i,)))
        few = compile_program(rows, (0, 1))
        direct = compile_program(rows, (0, 1), cap=8, prefer_reads=True)
        self.assertEqual((len(few.rules), len(direct.rules)), (4, 8))
        pair = [self.event["request"], self.event["other"]]
        programs = {"few": few, "direct": direct}
        for method in ("few", "direct", "ledger", "compact_ledger"):
            for r in rows:
                def lookup(ref):
                    return r.replies[("A", "B").index(ref)]

                mem = packet([pair, encode(method, r.observed, programs)])
                result = choose(method, mem, programs, lookup)
                mask = sum(1 << pair.index(order) for order in result)
                self.assertEqual(r.rewards[mask], 1)
        controls = dict(swaps(rows))
        self.assertEqual(len(controls), 16)
        self.assertEqual(controls["0000"], direct)
        self.assertNotEqual(controls["1111"], direct)

    def test_credit_and_query_frontier(self):
        rows = [r for r in toy_rows("PDU", 2) if r.observed != "UU"]
        report = analyze(rows, KEYS, swaps)
        self.assertEqual(report["reads_per_12"], {n: 16 - n for n in range(4, 9)})
        self.assertEqual(report["code_histogram"], {4: 7, 5: 8, 6: 1})
        for assignment in report["assignments"].values():
            self.assertFalse(assignment["eight_blocks_changed"])
            self.assertFalse(assignment["eight_addresses_changed"])
            if assignment["codes"] == 4:
                self.assertEqual(assignment["frozen_correct_out_of_12"], 12)

    def test_alternative_successful_subsets_can_share_a_code(self):
        # In an abstract dispatch example either route works in the first
        # context. Only route 2 works in the second. A first-match policy
        # discards a perfectly reusable solution.
        rows = [Trial("x", (), (0, 1, 1, 0)), Trial("y", (), (0, 0, 1, 0))]
        program = compile_program([minimal_success(r) for r in rows], (), cap=1)
        self.assertEqual(program.resume(0, ()), 2)
        greedy = [Trial("x", (), (0, 1, 0, 0)), rows[1]]
        self.assertIsNone(compile_program(greedy, (), cap=1))

    @skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "requires pinned retail checkout")
    def test_pinned_offline_replay(self):
        folder = Path(os.environ["AGENTMEM_TAU_RETAIL"])
        primary = run(folder)
        self.assertEqual(primary["same_order"]["last"]["omitted"], 1)
        self.assertEqual(primary["same_order"]["split"]["errors"], 1)
        self.assertEqual(primary["two_orders"]["missing"]["compiled"]["resolved"], 3)
        self.assertEqual(primary["two_orders"]["silent_stale"]["ledger"]["duplicate_attempts"], 1)
        result = experiment(folder)
        self.assertEqual(result["test_ids"], [23, 29, 96, 108])
        self.assertTrue(result["minimal_agrees_with_clean"])
        self.assertEqual(sum(result["matched_swaps_resolved"].values()), 32 * 16)
        self.assertEqual(result["results"]["terminal"]["resolved"], 12)
        for method in ("minimal", "ledger"):
            record = result["results"][method]
            self.assertEqual((record["resolved"], record["duplicate_attempts"]), (48, 0))
            self.assertEqual(record["reads_0"] + record["reads_1"], 32)
