import json
import os
import unittest
from itertools import combinations, product
from pathlib import Path

from experiments.latebind.audit import echoes
from experiments.latebind.credit import Ticket, add, decode, lower, size, tag
from experiments.latebind.many import bound, layout, recover, size_many, stream
from experiments.latebind.paths import Memory, mark, propose
from experiments.latebind.study import archive, assign, run


class LateBindTest(unittest.TestCase):
    def test_capacity(self):
        for k, audit, guard in product(range(1, 9), (False, True), (False, True)):
            n = 4**k-1
            self.assertEqual(size(n, audit, guard), lower(n, audit, guard))

    def test_all_small_transcripts(self):
        # Exhaustively vary actions independently of the post-erasure observations.
        n = 3
        schedule = list(product(range(1, 4), repeat=2))
        for mask in range(512):
            pre = [(i, j, (mask >> t) & 1) for t, (i, j) in enumerate(schedule)]
            for audit in (False, True):
                packed = archive(pre, n, audit, True)
                self.assertEqual(len(packed), 1)
                for patch in range(4):
                    for exception in [None, *schedule]:
                        late = [(i, j, x ^ (i == patch) ^ ((i, j) == exception)) for i, j, x in pre]
                        self.assertEqual(assign(packed, reversed(late), n, audit, True),
                                         (patch, exception if audit else None))

    def test_pairs_any_fault(self):
        n = 15
        for audit in (False, True):
            pilots = list(product(range(1, n+1), range(1, 4)))
            for x, y in combinations(range(1, n+1), 2):
                for error in [None, *pilots]:
                    msg = Ticket(audit, True)
                    for i, j in product((x, y), (1, 2, 3)):
                        msg.observe(i, j, 1)
                    if error:
                        msg.observe(*error, 1)
                    with self.assertRaises(ValueError):
                        msg.finish(n)
                    self.assertEqual(decode(n, msg.lanes, audit)[0], x ^ y)

    def test_outside_the_promise(self):
        # Two isolated bad outcome bits on one rule imitate a genuine defect.
        ticket = Ticket(True, True)
        ticket.observe(4, 1, 1)
        ticket.observe(4, 2, 1)
        self.assertEqual(ticket.finish(15), (4, (4, 3)))
        # Three distinct systematic defects may still damage a fourth rule.
        ticket = Ticket(False, True)
        for i, j in product((1, 2, 4), (1, 2, 3)):
            ticket.observe(i, j, 1)
        self.assertEqual(ticket.finish(15), (7, None))

    def test_append_without_replay(self):
        for audit in (False, True):
            state = Ticket(audit, True)
            for i in range(1, 65):
                for j in (1, 2, 3):
                    state.observe(i, j, i == 2)
                state = Ticket.open(i, state.seal(i), audit, True)
            state.observe(64, 3, 1)
            self.assertEqual(state.finish(64), (2, (64, 3) if audit else None))
            self.assertEqual(add(tag(1, 1), tag(1, 1)), (0, 0, 0, 0))

    def test_arbitrary_fault_sets(self):
        for n in range(1, 9):
            self.assertEqual(layout(n)[-1], bound(n))
            schedule = list(product(range(1, n+1), (1, 2, 3)))
            for audit in (False, True):
                pre = [(i, j, (i+j) % 2) for i, j in schedule]
                packed = stream(n, pre, audit)
                for mask in range(1 << n):
                    broken = tuple(i for i in range(1, n+1) if mask & (1 << (i-1)))
                    for exception in [None, *schedule]:
                        late = [(i, j, x ^ (i in broken) ^ ((i, j) == exception)) for i, j, x in pre]
                        final = stream(n, reversed(late), audit, packed)
                        self.assertEqual(recover(n, final, audit),
                                         (broken, exception if audit else None))
        for k in range(1, 9):
            n = 4**k-1
            self.assertEqual(size_many(n, True), bound(n, True))

    def test_new_shapes(self):
        rows = [([f"Put {k} {a}", f"Revise {b} for {k}"], f"Read {k}",
                 [("emit", "x", value)])
                for k, a, b, value in [("w", "aa", "bb", "aa"), ("z", "gg", "hh", "hh")]]
        rule, _, _ = propose(rows)
        m = Memory(rule, 1)
        m.step("Revise r for y")
        m.step("Put y q")
        self.assertEqual(m.step("Read y"), "r")
        self.assertEqual(mark(rule, *rows[0]), 0)
        self.assertIsNone(mark(rule, rows[0][0], rows[0][1], []))
        log = {"transcript": "[user] Read w\n[tool emit] ...\n[user] Other\n[tool emit] ...",
               "tool_calls": [{"name": "emit", "args": {"x": "aa"}, "out": '{"error": "done"}'},
                              {"name": "emit", "args": {"x": "aa"}, "out": '{"y": "aa"}'}]}
        self.assertEqual(echoes(log, "Read w", rule), set())
        log["tool_calls"][0]["out"] = '{"z":"aa"}'
        self.assertEqual(echoes(log, "Read w", rule), {"z"})
        with self.assertRaises(ValueError):
            propose(rows[:1])

    @unittest.skipUnless(os.environ.get("AGENTMEM_MERIT"), "pinned MERIT traces not supplied")
    def test_trace_replay(self):
        path = Path(__file__).parents[1]/"experiments"/"latebind"/"results.json"
        report = run(Path(os.environ["AGENTMEM_MERIT"]))
        self.assertEqual(json.loads(json.dumps(report)), json.loads(path.read_text("utf8"))["merit"])
