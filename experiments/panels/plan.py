"""Compile a scalar test per stage from finite vertices of allowed write laws."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

from .laws import quality


@dataclass(frozen=True)
class Test:
    rows: tuple
    yes: tuple
    value: F

    def step(self, probabilities):
        """Law of the next full observation for each initial cue."""
        left, right = self.rows
        return tuple(tuple((1-w)*a + w*b for a, b in zip(left, right))
                     for w in probabilities)


def stage(vertices):
    """A TV comparison and an exclusive-event comparison on the same interface."""
    if (not vertices or len({len(v) for v in vertices}) != 1
            or any(min(v) < 0 or sum(v) != 1 for v in vertices)):
        raise ValueError("provide normalized rows with common alphabet")
    ordinary, rare = [], []
    for a, b in product(vertices, repeat=2):
        ordinary.append(Test((a, b), tuple(i for i, (x, y) in enumerate(zip(a, b)) if x < y),
                             sum((max(y-x, F(0)) for x, y in zip(a, b)), F(0))))
        event = tuple(i for i, (x, y) in enumerate(zip(a, b)) if x == 0 and y > 0)
        rare.append(Test((a, b), event, sum((b[i] for i in event), F(0))))
    return tuple(max(options, key=lambda t: t.value) for options in (ordinary, rare))


def scores(stages):
    """Prefix decision gain squared times suffix exclusive mass."""
    left, right = [F(1)], [F(1)]
    for d, _ in stages:
        left.append(left[-1] * d.value**2)
    for _, e in reversed(stages):
        right.append(right[-1] * e.value)
    return tuple(a*b for a, b in zip(left, reversed(right)))


def compile_tests(stages, cut=None):
    if not stages:
        raise ValueError("at least one update")
    if cut is None:
        values = scores(stages)
        cut = values.index(max(values))
    if not 0 <= cut <= len(stages):
        raise ValueError(cut)
    return tuple(choices[int(i >= cut)] for i, choices in enumerate(stages))


def evaluate(tests):
    weights = (F(0), F(1))
    for test in tests:
        last = test.step(weights)
        weights = tuple(sum((row[i] for i in test.yes), F(0)) for row in last)
    return last


def orders(k, *, return_rows=False):
    noisy = stage(((F(9, 10), F(1, 10)), (F(1, 10), F(9, 10))))
    one_sided = stage(((F(1), F(0)), (F(1, 2), F(1, 2))))
    result = {}
    for name, schedule in (("noisy_first", [noisy]*k + [one_sided]*k),
                           ("noisy_last", [one_sided]*k + [noisy]*k)):
        if return_rows:
            result[name] = evaluate(compile_tests(schedule))
            continue
        costs = scores(schedule)
        chosen = compile_tests(schedule)
        action = compile_tests(schedule, len(schedule))
        optimum, _ = quality(evaluate(action))
        tv, j = quality(evaluate(chosen))
        result[name] = dict(cut=costs.index(max(costs)), best_tv=float(optimum),
                            score=float(max(costs)), tv=float(tv), info=float(j))
    return result
