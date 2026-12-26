"""Verify optimal one-bit gains for cyclic orders and independent blocks."""

import json
from itertools import chain, product
from math import isclose

from agentmem.recode import compile_plan


DELTA = 0.25


def check(n, blocks):
    # Read all pair symbols first, then stream i_1, j_1, ..., i_B, j_B.
    prefixes = tuple(product(product(range(n), repeat=2), repeat=blocks))
    words = [p + tuple(chain.from_iterable(p)) for p in prefixes]
    goals = []
    for query in product(range(n), repeat=blocks):
        goals.append([
            DELTA ** sum((i - q) % n > (j - q) % n for (i, j), q in zip(p, query))
            for p in prefixes
        ])

    expected = {blocks: DELTA ** (blocks * (1 - 1 / n))}
    if blocks == 1:
        expected.update({0: 1.0, 2: 0.0})
    gains = {}
    for reveal, target in sorted(expected.items()):
        plan = compile_plan(words, goals, reveal=reveal)
        gains[reveal] = plan.gain
        if not isclose(plan.gain, target, rel_tol=1e-10):
            raise AssertionError((n, blocks, reveal, plan.gain, target))
        if not target:
            if plan.reason != "magnitude":
                raise AssertionError((n, reveal, plan.reason))
            continue
        for q, row in enumerate(goals):
            for word, goal in zip(words, row, strict=True):
                response = plan.response(word, q)
                if not isclose(response, target * goal, rel_tol=1e-10):
                    raise AssertionError((n, reveal, q, word, response, target * goal))
    return dict(n=n, blocks=blocks, words=len(words), queries=len(goals), gains=gains)


def main():
    single = [check(n, 1) for n in range(2, 8)]
    multi = [check(n, b) for n, b in [(2, 2), (2, 3), (3, 2)]]
    print(json.dumps(dict(delta=DELTA, single=single, multi=multi)))


if __name__ == "__main__":
    main()
