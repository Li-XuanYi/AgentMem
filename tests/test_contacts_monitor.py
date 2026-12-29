import unittest
from itertools import product

from experiments.contacts.monitor import exact, minimal, required, step
from experiments.contacts.language import Lexicon
from experiments.contacts.unified import Writer


class StateCountTests(unittest.TestCase):
    def test_all_interleavings(self):
        for n in range(7):
            for stream in product(range(4), repeat=n):
                expected = sum(exact([x % 2 for x in stream if x//2 == i]) for i in range(2))
                for budget in range(3):
                    s = 0, 0
                    for x in stream:
                        s = step(s, x//2, x % 2, budget)
                    self.assertEqual(s[0], min(expected, budget+1))

    def test_minimal(self):
        for tokens in range(1, 6):
            for cost in range(6):
                count = required(tokens, cost)
                self.assertEqual(minimal(tokens, cost), (count, count))
        self.assertEqual(required(3, 1), 6)
        self.assertEqual(required(10, 0), 2)
        with self.assertRaises(ValueError):
            required(0, 0)


class TypedWriterTests(unittest.TestCase):
    def test_identical_state_answers_several_queries(self):
        lex = Lexicon(("A", "B", "C"), (("pen", "key"), ("hut", "garden", "hall")), ())
        events = [(1, 0, "A", "hut"), (0, 1, "A", "pen"), (1, 0, "B", "hut"),
                  (2, 0, ("A", "B"), "pen"), (1, 0, "B", "hall")]
        for mode in ("learn", "last", "fifo"):
            w = Writer(lex, 0, {1: "live"}, (0, 1), mode)
            for e in events:
                w.write(e)
            before = bytes(w.raw)
            for task, q, gold in [(5, "Who gave the pen?", "A"), (5, "Who received the pen?", "B"),
                                  (5, "Who gave the pen to B?", "A"), (5, "Who did A give the pen to?", "B"),
                                  (5, "What did A give to B?", "pen"), (7, "B?", "one"), (8, "A?", "nothing"),
                                  (2, "pen?", "hall"), (3, "pen hall?", "hut")]:
                self.assertEqual(w.answer(task, q), gold)
            self.assertEqual(before, w.raw)
            w.write((2, 0, ("B", "C"), "key"))
            self.assertEqual(w.answer(5, "Who gave the pen?"), "" if mode == "last" else "A")


if __name__ == "__main__":
    unittest.main()
