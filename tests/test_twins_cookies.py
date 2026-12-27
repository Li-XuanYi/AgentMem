import unittest
from collections import Counter, defaultdict
from itertools import product
from unittest.mock import patch

from experiments.twins import cookies


class CookieTaskTest(unittest.TestCase):
    def test_all_starting_states_and_one_event(self):
        with patch("socket.create_connection", side_effect=AssertionError("network")):
            self.assertEqual(cookies.validate(), {
                "starting_states": 9,
                "transitions": 63,
                "query_checks_including_starts": 288,
            })

    def test_duplicate_values_are_hidden_until_an_overwrite(self):
        read = cookies.real_answers
        self.assertEqual(read((1,)), (1, 0, 1, 0))
        self.assertEqual(read((1, 6)), read((1,)))
        self.assertEqual(read((1, 4)), (0, 1, 0, 1))
        self.assertEqual(read((1, 6, 4)), (0, 1, 1, 1))
        self.assertEqual(read((1, 6, 4, 3)), (0, 1, 1, 1))  # Foreign domain.
        self.assertEqual(read((1, 6, 4, 5)), (0, 0, 1, 0))  # Delete root.
        self.assertEqual(read((1, 6, 4, 2)), (0, 1, 0, 1))  # Delete /lab.

    def test_window_optima_against_all_three_event_histories(self):
        groups = {width: defaultdict(Counter) for width in (1, 2)}
        for events in product(range(cookies.K), repeat=3):
            truth = cookies.real_answers(events)
            self.assertEqual(cookies._ledger(events), truth)
            for width, counts in groups.items():
                counts[events[-width:]][truth] += 1
        for width, counts in groups.items():
            table, optima = cookies._window_decoders(3, width)
            bits = vectors = 0
            for suffix, frequencies in counts.items():
                marginal, joint = table[suffix]
                top = max(frequencies.values())
                self.assertEqual(frequencies[joint], top)
                vectors += top
                for q, prediction in enumerate(marginal):
                    per_bit = Counter(row[q] for row in frequencies.elements())
                    self.assertEqual(per_bit[prediction], max(per_bit.values()))
                    bits += per_bit[prediction]
            self.assertEqual(optima["query_accuracy"], bits / (cookies.Q * cookies.K**3))
            self.assertEqual(optima["all_correct_rate"], vectors / cookies.K**3)

    def test_fresh_long_streams(self):
        result = cookies.audit(count=4, length=1024, seed=29002)
        self.assertEqual(result["streams"]["set_cookie_events"], 4096)
        self.assertEqual(result["empirical"]["ledger_4bit"]["correct_queries"], 16)
        self.assertEqual(result["empirical"]["ledger_4bit"]["all_correct_streams"], 4)


if __name__ == "__main__":
    unittest.main()
