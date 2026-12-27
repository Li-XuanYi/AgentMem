"""Streaming invariants, constructive bounds, outcome proofs and challenge generation."""

import json
import unittest
from itertools import combinations, product
from pathlib import Path
from random import Random

from experiments.deferred.bound import decoder, encode, shape
from experiments.deferred.summary import Record, Rule, consume, dot, run, separate
from experiments.deferred.synthesis import Trial, fit, infer, invent_tests, predict, verify


class Deferred(unittest.TestCase):
    def test_composition_and_installation(self):
        rng = Random(27)
        for d in range(3):
            for _ in range(12):
                k = 3
                word = [rng.randrange(8) for _ in range(31)]
                a, b, c = (consume(k, w, d) for w in (word[:8], word[8:19], word[19:]))
                whole = consume(k, word, d)
                self.assertEqual(whole.pack(), a.concat(b).concat(c).pack())
                self.assertEqual(whole.pack(), a.concat(b.concat(c)).pack())
                self.assertEqual(whole.base().pack(), consume(k, word, 0).pack())
                self.assertEqual(whole.pack(), Record.unpack(k, d, whole.pack()).pack())
                with self.assertRaises(ValueError):
                    Record.unpack(k, d, whole.pack()[:-1])
                gates = [rng.randrange(1 << (k << j)) for j in range(d)]
                restored = whole
                for gate in gates:
                    _, restored = restored.install(gate)
                for _ in range(16):
                    rule = Rule(*(rng.randrange(1 << (k << d)) for _ in range(3)))
                    self.assertEqual(restored.read(rule), run(word, k, gates, rule))
                if d:
                    state, active = a.install(gates[0])
                    for x in word[8:]:
                        active.append(x | ((x*state) << k))
                        state ^= dot(x, gates[0])
                    final, target = whole.install(gates[0])
                    self.assertEqual((state, active.pack()), (final, target.pack()))

    def test_exact_distinguishing_rule(self):
        records = {}
        for n in range(5):
            for w in product(range(4), repeat=n):
                r = consume(2, w, 0)
                records[r.pack()] = r
                self.assertIsNone(separate(r, r))
        for x, y in combinations(records.values(), 2):
            rule = separate(x, y)
            self.assertNotEqual(x.read(rule), y.read(rule))

    def test_lower_bound_index(self):
        rng = Random(41)
        for d in range(3):
            width, n = shape(d, 2)
            bits = [rng.randrange(2) for _ in range(n)]
            word = list(encode(d, 2, bits))
            self.assertEqual(len(word), len(list(encode(d, 2, [0]*n))))
            for i in range(n):
                gates, rule = decoder(d, 2, i)
                self.assertEqual(bits[i], run(word, width, gates, rule))
                if d == 1:
                    _, record = consume(width, word, d).install(gates[0])
                    self.assertEqual(bits[i], record.read(rule))

    def test_failure_certificates(self):
        # A one-bit update on a repeated symbol cannot tell 2 from 4.
        cases = [(0, ((1, 0),), 1), (0, ((1, 0),), 0)]
        rule, clauses = infer(cases, 1)
        self.assertIsNone(rule)
        self.assertTrue(verify(cases, 1, clauses))
        self.assertFalse(verify(cases, 1, clauses[:-1]))
        self.assertFalse(verify(cases, 1, [(0, 0, 1)]))
        data = [Trial(consume(1, [1]*n), 0, 0, 1-bit) for n, bit in ((2, 1), (4, 0))]
        self.assertIsNone(fit(data, gates=False)[0])
        model, st = fit(data, check=True)
        self.assertEqual(model[0], 1)
        self.assertEqual(st["rejected"], 1)
        self.assertEqual([predict(model, t.record, 0) for t in data], [1, 0])

    def test_test_generation(self):
        data = [Trial(consume(2, [1, 1]), 0, 0, 1)]
        model, _ = fit(data)
        length, word, q, other = invent_tests(data, model)[0]
        self.assertEqual(length, 1)
        record = consume(2, [1 << i for i in word])
        self.assertNotEqual(predict(model, record, q), predict(other, record, q))
        self.assertEqual(predict(other, data[0].record, 0), 0)

    def test_checked_in_results(self):
        folder = Path(__file__).resolve().parents[1] / "experiments" / "deferred"
        reports = json.loads((folder/"results.json").read_text("utf8"))
        for report in reports:
            self.assertEqual(report["scores"]["synthesis"], report["scores"]["whole_stream"])
            self.assertFalse(report["fit"]["one_bit"])
        audit = json.loads((folder/"challenge.json").read_text("utf8"))
        self.assertEqual(audit["correct_on_remaining"], [0, 15])
        self.assertEqual(audit["active"]["correct"], 16)
