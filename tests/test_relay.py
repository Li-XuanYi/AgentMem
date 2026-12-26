from itertools import product
from random import Random
from unittest import TestCase

from agentmem.relay import Relations, learn


def words(size):
    return product((0, 1), repeat=size)


def state_after(writer, prefix):
    state = 0
    for t, bit in enumerate(prefix):
        state = writer[t][state][bit]
    return state


class Table:
    """Fair binary decisions with dyadic terminal means, in lexicographic order."""

    def __init__(self, size, values):
        self.size = size
        self.outcomes = dict(zip(words(size), values, strict=True))
        self.mean, self.signature = {}, {}
        for t in range(size + 1):
            for h in words(t):
                row = [self.outcomes[h + z] for z in words(size - t)]
                self.mean[h] = sum(row) / len(row)
                self.signature[h] = tuple(y - self.mean[h] for y in row)

    def covariance(self, program, i, j):
        # Average over independent histories in each cell with a shared suffix.
        def response(cell):
            rows = [self.signature[h] for h in words(len(program))
                    if state_after(program, h) == cell]
            return tuple(sum(column) / len(rows) for column in zip(*rows))

        a, b = response(i), response(j)
        return sum(x * y for x, y in zip(a, b, strict=True)) / len(a)

    def gain(self, h):
        return (self.mean[h + (1,)] - self.mean[h + (0,)]) / 2

    def effect(self, port):
        total = 0.
        for word in self.outcomes:
            for t, signs in enumerate(port.signs):
                h = word[:t]
                sign = signs[state_after(port.writer, h)]
                if sign:
                    total += sign * self.gain(h)
                    break
        return total / len(self.outcomes)

    def fit(self, capacity=32, floor=0.):
        return learn(self.size, self.covariance,
                     lambda p, q: self.effect(p) * self.effect(q),
                     gap=1e-6, capacity=capacity, floor=floor)


class TestRelay(TestCase):
    def test_all_prefix_classes_and_credits(self):
        rng = Random(107)
        for size in range(1, 6):
            for trial in range(8):
                with self.subTest(size=size, trial=trial):
                    table = Table(size, (rng.randint(-4, 4) / 4 for _ in words(size)))
                    model = table.fit()
                    for t in range(size + 1):
                        # Compare partitions independently of the class names.
                        pairs = {(state_after(model.writer, h), table.signature[h])
                                 for h in words(t)}
                        self.assertEqual(len(pairs), len({i for i, _ in pairs}))
                        self.assertEqual(len(pairs), len({s for _, s in pairs}))
                    self.assertTrue(all(pair == (0, 0) for pair in model.writer[-1]))

                    port, strength = model.compile()
                    signed = table.effect(port)
                    self.assertAlmostEqual(abs(signed), strength)
                    orientation = 1 if signed >= 0 else -1
                    for word, y in table.outcomes.items():
                        credits = tuple(model.explain(iter(word), orientation))
                        expected = tuple(table.mean[word[:t+1]] - table.mean[word[:t]]
                                         for t in range(size))
                        self.assertEqual(credits, expected)
                        self.assertAlmostEqual(sum(credits), y - table.mean[()])

    def test_offset_equivalence_and_capacity(self):
        # Both histories have the same future response despite different means.
        model = Table(2, (-1, -.5, .5, 1)).fit(capacity=1)
        self.assertEqual(model.writer, (((0, 0),), ((0, 0),)))
        self.assertEqual(model.gains, ((.75,), (.25,)))
        # Equal means and variances alone do not imply equivalent responses.
        with self.assertRaises(OverflowError):
            Table(2, (-1, 1, 1, -1)).fit(capacity=1)

    def test_best_stopping_rule_and_prefix_consumption(self):
        table = Table(3, (.75, -.75, .75, -.75, -1, -1, 1, 1))
        port, strength = table.fit().compile()
        # Exhaust all stopping sets on the full tree. At each stop the best
        # local sign gives |D|, even for policies with unrestricted memory.
        nodes = [h for t in range(3) for h in words(t)]
        best = 0.
        for flags in words(len(nodes)):
            stops = {h for h, take in zip(nodes, flags) if take}
            total = sum(next((abs(table.gain(w[:t])) for t in range(3)
                              if w[:t] in stops), 0.) for w in table.outcomes)
            best = max(best, total / len(table.outcomes))
        self.assertEqual(best, .875)
        self.assertEqual(strength, best)
        self.assertEqual(table.effect(port), best)
        for word in table.outcomes:
            coins = iter(word)
            t, sign = (1, 1) if word[0] else (2, -1)
            self.assertEqual(port.select(coins), (t, sign))
            self.assertEqual(tuple(coins), word[t:])

    def test_unidentified_orientation_and_weak_signal(self):
        a = Table(2, (1, 0, -.5, -1)).fit()
        b = Table(2, (-1, 0, .5, 1)).fit()
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            tuple(a.explain((0, 1), 0))
        for model in (Table(2, (.5,) * 4).fit(), Table(1, (-.25, .25)).fit(floor=.1)):
            port, strength = model.compile()
            self.assertEqual(strength, 0.)
            self.assertIsNone(port.select(iter((0,) * len(model.writer))))

    def test_signed_credit_after_cross_task_calibration(self):
        anchor = Table(1, (-.5, .5))
        target = Table(2, (1, 0, -.5, -1))
        reference, a = anchor.fit().compile()
        model = target.fit()
        port, b = model.compile()
        contact = anchor.effect(reference) * target.effect(port)
        self.assertEqual(contact, -a * b)

        relations = Relations()
        relations.add(0b11, 1 if contact > 0 else -1)
        self.assertIsNone(relations.read(0b10))
        relations.add(0b01, 1)
        orientation = relations.read(0b10)
        self.assertEqual(orientation, -1)
        for word, y in target.outcomes.items():
            self.assertEqual(sum(model.explain(word, orientation)), y - target.mean[()])


class TestRelations(TestCase):
    def test_every_query_against_consistent_assignments(self):
        relations = Relations()
        assignments = list(range(16))

        def sign(bits, mask):
            return (-1) ** (bits & mask).bit_count()

        for mask, rhs in [(3, -1), (6, 1), (5, -1), (12, -1), (8, -1)]:
            consistent = [x for x in assignments if sign(x, mask) == rhs]
            self.assertTrue(consistent)
            self.assertEqual(relations.add(mask, rhs), consistent != assignments)
            assignments = consistent
            for query in range(16):
                possible = {sign(x, query) for x in assignments}
                expected = possible.pop() if len(possible) == 1 else None
                self.assertEqual(relations.read(query), expected)
        with self.assertRaises(ValueError):
            relations.add(3, 1)
        self.assertEqual(relations.read(3), -1)
