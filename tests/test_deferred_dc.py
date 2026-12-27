"""Check the exact decoder and the single-action diagnostic independently."""

from itertools import product
from pathlib import Path
from random import Random
import unittest

from experiments.deferred import dc


ROOT = Path(__file__).resolve().parents[1] / ".aris" / "dc-5251292"


def direct(word, operations):
    state = 0
    for letter in word:
        state = (state, 1 - state, 0, 1)[operations[letter]]
    return state


def encode(operations):
    def mask(indices):
        return sum(1 << i for i, op in enumerate(operations) if op in indices)

    return dc.Program(mask((1,)), mask((2, 3)), mask((3,)))


class TestDeferredDC(unittest.TestCase):
    def test_all_three_letter_machines(self):
        machines = [(ops, encode(ops)) for ops in product(range(4), repeat=3)]
        for length in range(6):
            for word in product(range(3), repeat=length):
                record, recent, n = dc.seal(iter(word))
                x = dc.unpack(record)
                self.assertEqual(n, length)
                self.assertEqual(x, dc.unpack(recent, True))
                for ops, p in machines:
                    self.assertEqual(x.read(p), direct(word, ops))

    def test_full_width_and_truncated_window(self):
        rng = Random(71)
        for n in (dc.CAPACITY, dc.CAPACITY + 1, 1000):
            word = list(range(32)) + [rng.randrange(32) for _ in range(n - 32)]
            record, recent, _ = dc.seal(word)
            self.assertEqual(len(record), len(recent))
            self.assertEqual(len(record), 153)
            self.assertEqual(len(dc.unpack(record).recent), 32)
            self.assertEqual(dc.unpack(recent, True), dc.unpack(dc.seal(word[-dc.CAPACITY:])[0]))
            for _ in range(100):
                ops = [rng.randrange(4) for _ in range(32)]
                self.assertEqual(dc.unpack(record).read(encode(ops)), direct(word, ops))
        with self.assertRaises(ValueError):
            dc.seal([32])

    def test_only_visible_fields(self):
        steps = [dict(action="move", text="one\ntwo"), dict(action="stop", text="one")]
        original = list(dc.events(steps))
        steps[0].update(answer="hidden", pair_id=42, task="private")
        self.assertEqual(original, list(dc.events(steps)))
        self.assertEqual(len(original), 5)

    def test_fit_uses_only_logged_action(self):
        rows = [(dc.seal([i])[0], b"a", i) for i in (0, 1) * 5]
        rows.extend((dc.seal([])[0], b"b", i) for i in (0, 1) * 5)
        model, stats = dc.fit(rows, "deferred", 3)
        self.assertEqual(len(dc.FIXED), 247)
        self.assertLessEqual(stats["tests"], dc.ROUNDS * len(dc.FIXED))
        self.assertEqual(model.predict([b"a", b"b"], dc.unpack(rows[0][0])), b"b")
        self.assertEqual(model.predict([b"a", b"b"], dc.unpack(rows[1][0])), b"a")
        blind, _ = dc.fit([(None, a, y) for _, a, y in rows], "blind", 3)
        shuffled, _ = dc.fit(rows, "shuffle", 3)
        self.assertEqual(blind.base, model.base)
        self.assertEqual(shuffled.base, model.base)
        self.assertFalse(blind.rules)

    @unittest.skipUnless(all((ROOT / f"carousel_{k}.jsonl").is_file()
                             for k in ("mem", "pairs")), "DC-Bench unavailable")
    def test_release_one_logged_action_per_pair(self):
        log, tests, cost = dc.dataset(ROOT, "carousel", dc.SEED)
        self.assertEqual(cost["feedback_bits"], len(tests))
        self.assertEqual(len(log), 100)
        self.assertEqual({r[0] for r in log}, set(range(5)))
        rng = Random(dc.SEED)
        for row, (fold, menu, sides) in zip(log, tests):
            s, w, accepted = sides[rng.randrange(2)]
            action = rng.choice(menu)
            self.assertEqual(row, (fold, s, w, action, int(action in accepted)))
