from collections import Counter
from itertools import product
from unittest import TestCase

from agentmem.bridge import compile_bridge, intervals
from agentmem.relay import Concept


SIGNS = (-1, 1)


def prefix_states(writer):
    """Keep one entry per fair prefix, including repeated states."""
    states = [0]
    for layer in writer:
        states = [child for s in states for child in layer[s]]
    return states


def exhaustive_scores(steps, gains, states):
    """Enumerate a sign on each edge, independently of any copy numbering."""
    scores = {}
    destinations = [r for pair in steps for r in pair]
    for labels in product(SIGNS, repeat=len(destinations)):
        # Edges can share storage exactly when both destination and sign agree.
        copies = len(set(zip(destinations, labels))) - len(set(destinations))
        for enter in product(SIGNS, repeat=len(steps)):
            total = 0.
            for s in states:
                for u in SIGNS:
                    bit = int(enter[s] * u > 0)
                    total += u * labels[2*s + bit] * gains[steps[s][bit]]
            score = total / (2 * len(states))
            scores[copies] = max(score, scores.get(copies, -1.))
    return scores


class TestBridge(TestCase):
    def check_bridge(self, prefix, steps, gains):
        time = len(prefix)
        width = len(gains)
        writer = prefix + (steps, ((0, 0),) * width)
        model = Concept(writer, tuple((0.,) * len(row) for row in writer[:-1]) + (gains,))
        states = prefix_states(prefix)
        scores = exhaustive_scores(steps, gains, states)
        ceiling = sum(abs(gains[r]) for r in prefix_states(writer[:-1])) / (2 * len(states))

        for budget in range(width + 2):
            with self.subTest(steps=steps, gains=gains, budget=budget):
                bridge = compile_bridge(model, time, budget)
                best, neg_cost = max((value, -cost) for cost, value in scores.items()
                                     if cost <= budget)
                self.assertEqual(bridge.time, time)
                self.assertEqual(bridge.gain, best)
                self.assertEqual(bridge.ceiling, ceiling)
                self.assertEqual(len(bridge.project), width - neg_cost)
                self.assertEqual(len(bridge.exit), len(bridge.project))
                self.assertEqual(len(bridge.split), -neg_cost)
                self.assertEqual(Counter(bridge.project),
                                 Counter(range(width)) + Counter(bridge.split))

                total = 0.
                for s in states:
                    actions = []
                    for u, v in product(SIGNS, repeat=2):
                        x, y, r = bridge.hop(s, u, v)
                        bit = int(x > 0)
                        refined = bridge.write[s][bit]
                        self.assertIn(refined, range(len(bridge.project)))
                        self.assertEqual(x, u * bridge.enter[s])
                        self.assertEqual(y, v * bridge.exit[refined])
                        self.assertEqual(r, bridge.project[refined])
                        self.assertEqual(r, steps[s][bit])
                        actions.append((x, y))
                        total += u * v * y * gains[r]
                    self.assertCountEqual(actions, product(SIGNS, repeat=2))
                self.assertEqual(total / (4 * len(states)), best)

    def test_exhaustive_two_source_states(self):
        prefix = (((0, 1),),)
        for gains in ((-.5,), (.25, -.75), (.5, 0., -.25)):
            for edges in product(range(len(gains)), repeat=4):
                if len(set(edges)) == len(gains):
                    self.check_bridge(prefix, (edges[:2], edges[2:]), gains)

    def test_unequal_prefix_masses_and_competing_splits(self):
        prefix = (((0, 1),), ((0, 1), (2, 2)))
        self.check_bridge(prefix, ((0, 1), (1, 2), (2, 0)), (.5, -.75, .25))
        self.check_bridge(prefix, ((0, 0), (1, 1), (2, 2)), (.75, 0., -.5))
        self.check_bridge((), ((0, 0),), (0.,))

    def test_long_interval_ignores_mixed_states_with_no_future_credit(self):
        middle = ((0, 1), (1, 2), (2, 2))
        writer = (((0, 1),), ((0, 1), (1, 2))) + (middle,) * 4 + (
            ((0, 1), (0, 2), (2, 2)), ((0, 0),) * 3)
        gains = (.25, -.5, 0.)
        model = Concept(writer, tuple((0.,) * len(row) for row in writer[:-1]) + (gains,))
        start, end = 1, len(writer) - 1
        orientation = (1, -1)
        observed = [[set() for _ in row] for row in writer]
        useful = [set() for _ in writer]
        # Enumerate whole paths to check both incoming signs and future reachability.
        for bits in product((0, 1), repeat=end):
            path = [0]
            for t, bit in enumerate(bits):
                path.append(writer[t][path[-1]][bit])
            u = orientation[path[start]] * (2 * bits[start] - 1)
            for t in range(start + 1, end + 1):
                observed[t][path[t]].add(u)
                if gains[path[end]]:
                    useful[t].add(path[t])

        result = intervals(model, start, end, orientation)
        self.assertEqual(len(result), end - start)
        for t, (mixed, live) in enumerate(result, start + 1):
            self.assertEqual(live, tuple(observed[t]))
            self.assertEqual(mixed, tuple(s for s, signs in enumerate(observed[t])
                                          if len(signs) == 2 and s in useful[t]))
        self.assertEqual(result[-1][1][2], frozenset(SIGNS))
        self.assertEqual(result[-1][0], (0,))

    def test_invalid_parameters(self):
        model = Concept((((0, 0),),) * 2, ((.25,), (-.5,)))
        for time, spare in ((-1, 0), (1, 0), (0, -1)):
            with self.assertRaises(ValueError):
                compile_bridge(model, time, spare)
        for start, end, signs in ((0, 0, (1,)), (0, 2, (1,)), (0, 1, (0,))):
            with self.assertRaises(ValueError):
                intervals(model, start, end, signs)
