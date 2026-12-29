import unittest
from itertools import product

from experiments.contacts.monitor import exact, minimal, required, step
from experiments.contacts.online import advance, matched_worlds
from experiments.contacts.language import Lexicon
from experiments.contacts.unified import Writer
from experiments.contacts.ambiguity import evidence, explanations, replay
from experiments.contacts.ports import ANCHOR


class ExplanationTests(unittest.TestCase):
    def test_same_record_two_worlds(self):
        records = [[(ANCHOR, 0, ((0, 0),)), (1, ANCHOR, ((1, 0),))]]
        worlds, rejected = explanations(records, (2, 2))
        self.assertEqual(worlds, {(0, 1): None, (1, 0): (0, 0)})
        self.assertEqual(rejected, {"one_failed_check": 2})
        self.assertEqual(worlds, replay(records, (2, 2)))

    def test_adjacent_failures_do_not_imply_repairability(self):
        records = [[(ANCHOR, 0, ()), (1, ANCHOR, ())]]
        worlds, rejected = explanations(records, (2, 2))
        self.assertEqual(worlds, {})
        self.assertEqual(rejected, {"inconsistent_pair": 4})
        self.assertEqual(worlds, replay(records, (2, 2)))

    def test_new_task_can_reveal_the_input_without_the_output(self):
        events = [(0, 3, "A", "x"), (1, 5, "B", "park"), (2, 0, ("A", "B"), "x")]
        self.assertEqual(evidence(events, 0, {3: "live"}), [(ANCHOR, 0, ((0, 0),))])


class StateCountTests(unittest.TestCase):
    def test_packed_machine_and_matched_worlds(self):
        self.assertEqual(matched_worlds(), [["live"], ["live", "snap"]])
        mapping = [(0, 0), (1, 0), (1, 1), (1, 2), (1, 4), (2, 0)]
        for key, bad, code in product(range(3), range(2), range(6)):
            update = advance(code, key, [bad], 3)
            self.assertEqual(mapping[update], step(mapping[code], key, bad, 1))
        with self.assertRaises(ValueError):
            advance(0, 0, [True], 6)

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
