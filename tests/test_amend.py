import unittest
from itertools import product

from experiments.amend.compiler import SearchLimit, check, compile_rule, observers, selectors, witness
from experiments.amend.cost import graph_extend, graph_read, pack, unpack
from experiments.amend.reader import batch, fast_read, reader
from experiments.amend.stress import separator
from experiments.amend.learn import Machine, learn
from experiments.amend.split import certify_filters, read, split
from experiments.amend.sql_fixture import score
from experiments.amend.study import chain, db, routes, run_routes, run_sql


class TestAmend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq = learn(2, chain)
        cls.sql = learn(3, db)
        cls.dual = learn(9, routes, depth=2)
        cls.ternary, _ = compile_rule(cls.sql, cap=3)

    def test_minimal_withdrawal_exposes_sql_pair(self):
        words = ("aaccab", "aaaccb")
        for w in words:
            self.assertEqual(score(w), 1)
            self.assertEqual([score(w[:i] + w[i+1:]) for i in range(6)], [1]*6)
        self.assertEqual([score(w[2:]) for w in words], [0, 1])
        x, y = [tuple("abc".index(a) for a in w) for w in words]
        mask, tail = witness(self.sql, x, y)
        self.assertEqual(mask.count(0), 2)
        self.assertNotEqual(*(db(tuple(zip(w, mask)) + tail) for w in (x, y)))
        with self.assertRaises(ValueError):
            score("a?")
        self.assertEqual(score("c"), 0)

    def test_suffix_probes_and_table(self):
        for m in (self.seq, self.sql, self.dual):
            for p, q in product(m.states, repeat=2):
                if p != q:
                    t = m.distinguish(p, q)
                    self.assertNotEqual(m.reward[m.run(t, p)], m.reward[m.run(t, q)])
        self.assertEqual([len(m.move) for m in (self.seq, self.sql, self.dual)], [3, 3, 4])

    def test_refuses_a_side_channel(self):
        # Two indistinguishable observations. Choosing different reference
        # branches would leave their identity in the stored reference state.
        m = Machine((((0, 1), (0, 1)), ((0, 1), (0, 1))), (0, 1), ((),))
        program = next(observers(m, ((0, 1), (0, 1)), None))
        error, _ = check(m, program)
        self.assertEqual(error["kind"], "excess")
        self.assertIsNone(check(m, program, exact=False)[0])

    def test_decode_matches_every_short_subsequence(self):
        for n in range(4):
            seen = {}
            for w in product(self.sql.letters, repeat=n):
                memory = self.ternary.encode(w)
                profile = []
                for mask in product((0, 1), repeat=n):
                    state = self.sql.run(zip(w, mask))
                    profile.append(state)
                    self.assertEqual(self.sql.reward[state], db(tuple(zip(w, mask))))
                    self.assertEqual(self.ternary.decode(self.sql, memory, mask), {state})
                self.assertEqual(seen.setdefault(tuple(profile), memory), memory)
            self.assertEqual(len(set(seen.values())), (3 ** n + 1) // 2)

    def test_program_repair_and_packing(self):
        program, log = compile_rule(self.seq)
        self.assertGreater(log["nodes"], 1)
        with self.assertRaises(SearchLimit):
            check(self.seq, program, max_nodes=1)
        self.assertIsNone(compile_rule(self.seq, "letter")[0])
        for kind in ("actual", "withdraw", "letter"):
            for rule in selectors(self.seq, kind):
                raw = next(observers(self.seq, rule, None))
                self.assertEqual(check(self.seq, raw, False)[0]["kind"], "loss")
        for w in product((0, 1), repeat=5):
            q, data, n = program.packed(w[2:], program.packed(w[:2]))
            self.assertEqual((q, tuple(map(int, format(data, f"0{n}b")))), program.encode(w))
            for bits in product((0, 1), repeat=5):
                pred = program.decode(self.seq, program.encode(w), bits)
                self.assertEqual(pred, {self.seq.run(zip(w, bits))})
        with self.assertRaises(ValueError):
            program.decode(self.seq, program.encode([1]), [])

    def test_discovered_factors(self):
        team = split(self.dual)
        self.assertTrue(certify_filters(self.dual, team))
        self.assertFalse(certify_filters(self.dual, team[:1]))
        self.assertEqual(len(team), 2)
        for w in product(self.dual.letters, repeat=2):
            memory = [c.feed(w) for c in team]
            for bits in product((0, 1), repeat=2):
                state = self.dual.run(zip(w, bits))
                self.assertEqual(read(self.dual, team, memory, bits), {state})
                self.assertEqual(routes(tuple(zip(w, bits))), self.dual.reward[state])
        self.assertEqual(run_routes(self.dual, team, 256)["correct"], 8)

    def test_matched_pairs(self):
        log = run_sql(self.sql, self.ternary, n=64, batches=3)
        self.assertEqual(log["hits"]["compiled_items"], 24)
        self.assertEqual(log["hits"]["direct_items"], 24)
        self.assertEqual(log["hits"]["factual_keep_items"], 12)

    def test_graph_batch_and_reverse_reader(self):
        table = reader(self.sql, self.ternary)
        for n in range(4):
            representations = {}
            for w in product(self.sql.letters, repeat=n):
                memory = self.ternary.encode(w)
                self.assertEqual(unpack(pack(*memory, 3), n), memory)
                part = batch(self.ternary, (0, ()), w[:1])
                self.assertEqual(batch(self.ternary, part, w[1:]), memory)
                old = graph_extend(self.sql, bytes(2), 0, w[:1])
                graph = graph_extend(self.sql, old, min(1, n), w[1:])
                self.assertEqual(graph, graph_extend(self.sql, bytes(2), 0, w))
                self.assertEqual(representations.setdefault(memory, graph), graph)
                for mask in product((0, 1), repeat=n):
                    actual = self.sql.run(zip(w, mask))
                    self.assertEqual(graph_read(self.sql, graph, mask), actual)
                    self.assertEqual(fast_read(table, memory, mask), actual)
            self.assertEqual(len(set(representations.values())), len(representations))

    def test_delay_and_no_split(self):
        actual = Machine(tuple(((min(12, q+1), min(12, q+1)),) for q in range(13)),
                         tuple([0]*12 + [1]))
        partial = learn(1, lambda path: int(len(path) >= 12))
        self.assertEqual(len(separator(actual, partial)), 12)
        self.assertIsNone(separator(actual, actual))
        cycle = Machine((((0, 1),), ((1, 2),), ((2, 0),)), (0, 0, 1))
        self.assertEqual(split(cycle), ())
