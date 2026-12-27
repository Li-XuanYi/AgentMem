"""No external data required for decision-memory study invariants."""

import unittest

from experiments.decision_memory.story.state import HAND, answer, curves, feedback, fit, parse
from experiments.decision_memory.story.study import probe


class TestDecisionStory(unittest.TestCase):
    q = "Where is the apple? "
    prefix = "John went to the bedroom. John grabbed the apple. "
    end = "John moved to the office."
    drop = "John travelled to the kitchen. John put down the apple there. "

    def test_reversal_with_equal_current_location(self):
        a = self.prefix
        b = self.prefix + "John left the apple. "
        self.assertEqual(answer(parse(a), self.q, HAND), answer(parse(b), self.q, HAND))
        self.assertEqual(answer(parse(a + self.end), self.q, HAND), "office")
        self.assertEqual(answer(parse(b + self.end), self.q, HAND), "bedroom")
        self.assertEqual(answer(parse(a + self.end), self.q, HAND, 0), "bedroom")

    def test_roles_and_last_distinct_location(self):
        es = parse(self.prefix + "Sandra journeyed to the hallway. " + self.drop
                   + "John went to the office. John got the milk.")
        self.assertEqual(answer(es, "Where was the apple before the kitchen?", HAND), "bedroom")

    def test_matched_signs_only(self):
        rows = [("got", (1, 2), 1), ("left", (1, 2), -1), ("took", (1, 3), 1)]
        rule, direct, n = fit(rows)
        self.assertEqual((rule, direct, n), ({"got"}, {"got", "took"}, 2))
        self.assertEqual(probe(rows, rule)["both"], 1)
        self.assertFalse(fit(rows[::2])[0])

    def test_stop_requires_clean_reversal(self):
        story = self.prefix + self.drop + self.end
        reward = lambda loc: int(loc == 5)
        self.assertEqual(curves(list(parse(story)), self.q, reward), ("put down", True, -1, 3))
        restore = list(parse(story + " John travelled to the kitchen."))
        self.assertFalse(curves(restore, self.q, reward)[1])
        self.assertIsNone(feedback(restore, self.q, reward))
        self.assertEqual(feedback(list(parse(story)), self.q, reward)[2], -1)
