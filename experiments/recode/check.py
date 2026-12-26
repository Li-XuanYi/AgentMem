"""Check the two-step compiler against exhaustive flip tables and small examples."""

import json
from itertools import product
from math import isclose

from agentmem.recode import compile_plan


SIGNS = (-1, 1)
WORDS = tuple(product(range(2), repeat=2))


def reachable(reveal):
    # Each binary kernel has a signed slope on the incoming mean. Nonzero
    # products keep their signs when every slope is replaced by its sign.
    # Thus any positive gain for sign targets also permits unit gain.
    paths = []
    for q in range(2):
        for x, y in WORDS:
            paths.append(((0, x, q if reveal == 0 else None),
                          (1, y, q if reveal <= 1 else None), (2, None, q)))
    keys = list(dict.fromkeys(key for path in paths for key in path))
    outputs = set()
    for flips in product(SIGNS, repeat=len(keys)):
        policy = dict(zip(keys, flips))
        outputs.add(tuple(policy[a] * policy[b] * policy[c] for a, b, c in paths))
    return outputs


def check(words, goals, reveal, expected):
    plan = compile_plan(words, goals, reveal=reveal)
    if not isclose(plan.gain, expected, abs_tol=1e-10):
        raise AssertionError((words, goals, reveal, plan.gain, expected))
    if expected and reveal < 2:
        # These examples have dyadic flip probabilities. Integrate two
        # independent uniform draws on a midpoint grid for each initial bit.
        grid = [(i + 0.5) / 16 for i in range(16)]
        for q, row in enumerate(goals):
            for (x, y), goal in zip(words, row):
                for initial in SIGNS:
                    total = 0
                    for u in grid:
                        bit = plan.step(initial, 0, x, q if reveal == 0 else None, u)
                        for v in grid:
                            final = plan.step(bit, 1, y, q, v)
                            if bit not in SIGNS or final not in SIGNS:
                                raise AssertionError((bit, final))
                            total += final
                    mean = total / len(grid) ** 2
                    if not isclose(mean, initial * expected * goal, abs_tol=1e-10):
                        raise AssertionError((goals, reveal, q, x, y, initial, mean))
    return plan.gain


def main():
    dense = []
    for reveal in range(3):
        possible = reachable(reveal)
        for pair in product(SIGNS, repeat=8):
            goals = [list(map(float, pair[:4])), list(map(float, pair[4:]))]
            check(WORDS, goals, reveal, float(pair in possible))
        dense.append(dict(reveal=reveal, pairs=256, unit_gain=len(possible)))

    # On 00, 01, 11 the targets (1, .25, .5) require the first-step
    # slope at 1 to be twice that at 0, so gain <= .5. Slopes (.5, 1)
    # and (1, .25) attain it. A query-dependent sign on 00 alone needs
    # access to the query before the second symbol.
    sparse = []
    words = ((0, 0), (0, 1), (1, 1))
    for goals, expected in [
        ([[0.25, 1.0, 0.5]], (1.0, 1.0, 1.0)),
        ([[1.0, 0.25, 0.5], [-1.0, 0.25, 0.5]], (0.5, 0.5, 0.0)),
    ]:
        gains = [check(words, goals, r, gain) for r, gain in enumerate(expected)]
        sparse.append(dict(goals=goals, gains=gains))
    print(json.dumps(dict(dense=dense, sparse_words=words, sparse=sparse)))


if __name__ == "__main__":
    main()
