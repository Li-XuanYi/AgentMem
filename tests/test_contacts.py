"""Small generated streams, no access to benchmark data."""
from itertools import product
import random
import unittest

from experiments.contacts.faults import corrupt
from experiments.contacts.grade import compare
from experiments.contacts.language import Memory, induce
from experiments.contacts.learn import Contact, contacts, fit, select_queries
from experiments.contacts.ports import (ANCHOR, brute, decode, deletion_oracle, limits,
                                        match, signature, solutions)


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.episodes = [f"{a} sets {v}. {a} links {x}. {a} closes {x}."
                         for a, v, x in product(("Nia", "Sol"), ("red", "blue"), ("pen", "key"))]
        self.lex = induce(self.episodes)
        self.parser = self.lex.parser()
        self.policy = {i: ("live" if "links" in t else "snap")
                       for i, (s, t) in enumerate(self.lex.patterns) if s == self.lex.sides.index(("key", "pen"))}
        self.side = self.lex.sides.index(("key", "pen"))

    def test_scan_noise_and_boundaries(self):
        text = "xNia sets red. Older text.  Nia sets blue. Sol closes key."
        events = list(self.parser(text))
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0][-2:], ("Nia", "blue"))
        self.assertEqual(len(list(self.parser("Nia sets blue" + " text."))), 0)

    def test_one_cell_two_reads(self):
        state = Memory(self.lex, self.side, self.policy)
        size = len(state.raw)
        for e in self.parser("Nia sets red. Nia links key. Nia sets blue."):
            state.write(e)
        self.assertEqual(state.answer(2, "key?"), "blue")
        self.assertEqual(state.answer(3, "key blue?"), "red")
        self.assertEqual(state.answer(7, "Nia?"), "one")
        self.assertEqual(state.answer(8, "Nia?"), "key")
        for e in self.parser("Nia closes key. Nia sets red."):
            state.write(e)
        self.assertEqual(state.answer(2, "key?"), "blue")
        self.assertEqual(state.answer(7, "Nia?"), "none")
        self.assertEqual(size, len(state.raw))

    def test_unlabelled_mode(self):
        events = [list(self.parser("Nia sets red. Nia links key. Nia sets blue. "
                                   "Nia closes key. Nia sets red. Sol sets blue. Sol links key."))]
        observations = list(contacts(events, self.lex.centers, self.side))
        self.assertEqual(len(observations), 2)
        self.assertEqual(fit(observations, self.policy)[0], self.policy)
        self.assertEqual(observations[0].gap, 2)

    def test_unknown_and_ambiguous(self):
        row = Contact(0, "Nia", "Sol", None, (("Sol", "blue"), ("Nia", "red")), 1)
        self.assertEqual(row.compatible("snap"), {"Sol", "Nia"})
        self.assertEqual(row.loss("free"), row.loss("snap"))
        self.assertEqual(select_queries({0: ["live"], 1: ["live", "snap"]},
                                        [(2, 0), (3, 1), (4, 1)]), [(3, 1)])

    def test_permutation_and_anchor(self):
        limits()
        with self.assertRaises(ValueError):
            match(["A", "A"], ["A"])
        edges = [(ANCHOR, 0, ((0, 1),)), (0, 1, ((0, 1), (1, 0)))]
        self.assertEqual(solutions((2, 2), edges), {(1, 0)})
        self.assertEqual(solutions((2, 2), edges+[(1, ANCHOR, ((1, 0),))]), set())
        with self.assertRaises(ValueError):
            solutions((2, 2), [(0, 1, ((0, 0), (1, 0)))])

    def test_solver_against_enumeration(self):
        rng = random.Random(561)
        for n in range(1, 5):
            for _ in range(100):
                width = tuple(rng.choice((2, 3)) for _ in range(n))
                groups = []
                for _ in range(3):
                    path = []
                    for _ in range(rng.randrange(1, 4)):
                        i, j = rng.choices(range(n), k=2)
                        a, b = (rng.sample(range(4), width[t]) for t in (i, j))
                        path.append((i, j, match(a, b)))
                    groups.append(path)
                oracle = brute(width, sum(groups, []))
                self.assertEqual(solutions(width, sum(groups, [])), oracle)
                stored = signature(width, groups)
                self.assertEqual(decode(width, stored, "strict"), oracle)
                self.assertEqual(decode(width, stored, "event"), deletion_oracle(width, groups))

    def test_one_event_two_failures(self):
        path = [(ANCHOR, 0, ((0, 0),)), (1, ANCHOR, ((1, 0),))]
        broken = corrupt(path, 0)
        code = signature((2, 2), [broken])
        self.assertNotIn((0, 1), decode((2, 2), code, "edge"))
        self.assertIn((0, 1), decode((2, 2), code, "event"))
        self.assertNotIn((0, 1), decode((2, 2), signature((2, 2), [[broken[0]], [broken[1]]]), "event"))

    def test_paired(self):
        self.assertEqual(compare([True]*5, [False]*5)["p"], 0.0625)
        self.assertEqual(compare([True]*1500, [True]*1500)["p"], 1.)
        with self.assertRaises(ValueError):
            compare([True], [])


if __name__ == "__main__":
    unittest.main()
