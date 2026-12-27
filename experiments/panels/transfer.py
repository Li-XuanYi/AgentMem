"""Discover missing concepts from post-compression statistics on new jobs."""

from dataclasses import dataclass
from functools import cache
from fractions import Fraction as F
from itertools import product
from math import log, sqrt

from .laws import propagation, quality


def sign(row, x):
    return 1 - 2*((row & x).bit_count() % 2)


@dataclass(frozen=True)
class Program:
    encode: tuple
    next_state: tuple
    response: tuple
    tests: tuple

    def run(self, x, events):
        q = self.encode[x]
        for a in events:
            q = self.next_state[q][a]
        return self.response[q]


def invent(size, events, measure, limit=None):
    """Refine only on disagreement in how a learned test moves across a write."""
    columns, tests = {}, [()]

    def read(test):
        if test not in columns:
            if len(columns) == limit:
                raise OverflowError("probe budget")
            columns[test] = measure(test)
        return columns[test]

    while True:
        labels = [tuple(read(t)[x] for t in tests) for x in range(size)]
        keys = list(dict.fromkeys(labels))
        encode = tuple(keys.index(label) for label in labels)
        targets = {}
        conflict = None
        for a, t in product(events, tests):
            probe = (a,) + t
            col = read(probe)
            for x, src in enumerate(encode):
                key = src, a, t
                if targets.setdefault(key, col[x]) != col[x]:
                    conflict = probe
                    break
            if conflict is not None:
                break
        if conflict is None:
            return finish(keys, encode, targets, events, tests)
        tests.append(conflict)


def finish(keys, encode, targets, events, tests):
    transitions = []
    for state in range(len(keys)):
        row = []
        for a in events:
            dest = tuple(targets[state, a, t] for t in tests)
            if dest not in keys:
                raise ValueError("unobserved successor")
            row.append(keys.index(dest))
        transitions.append(tuple(row))
    return Program(encode, tuple(transitions), tuple(key[0] for key in keys), tuple(tests))


# Simulator below. The eight symbols and two update events are public.
# Internal state, meaning and reward signs are inaccessible to invent().
SOURCE = (2, 1, 0, 3, 1, 3, 2, 0)
MOVES = ((2, 0, 3, 1), (1, 0, 2, 3))


def correct(x, path):
    q = SOURCE[x]
    for a in path:
        q = MOVES[a][q]
    return 1 if q >= 2 else -1


def summary(rows, row, target, epsilon, trials, rng):
    """Draw a sufficient-statistic batch for fresh iid jobs, not old task logs."""
    # x is uniform. The gate is 1 when sign(row,x) is positive.
    # Y is a signed success with expectation epsilon*target[x].
    # Only the (weight,Y) counts leave this simulator.
    probs = [sum(float(rows[int(sign(row, x) > 0)][w]) * (1+y*epsilon*t)
                 for x, t in enumerate(target)) / (2*len(target))
             for w in range(len(rows[0])) for y in (-1, 1)]
    return rng.multinomial(trials, probs).reshape(-1, 2)


@cache
def contrast(rows):
    j = float(quality(rows)[1])
    weights = tuple(float((b-a)/(a+b)) if a+b else 0.0 for a, b in zip(*rows))
    return j, weights


class Uncertain(ValueError):
    """A new test lacks sufficient independent terminal evidence."""


def fit_column(rows, summaries, *, delta=None):
    """Unbiased inverse up to a common positive reward scale, then threshold."""
    j, weights = contrast(rows)
    estimates = []
    for record in summaries:
        estimates.append(sum((int(y)-int(x))*w for (x, y), w in zip(record, weights)) / j)
    # Include the independent mean component. All row batches have equal size.
    mean = sum(sum(int(y)-int(x) for x, y in rec) for rec in summaries)/len(summaries)
    k = len(estimates)
    values = tuple(mean + sum(sign(r, x)*c for r, c in enumerate(estimates, 1))
                   for x in range(k+1))
    if delta is not None:
        if not 0 < delta < 1:
            raise ValueError(delta)
        totals = {sum(int(x)+int(y) for x, y in rec) for rec in summaries}
        if len(totals) != 1 or not min(totals):
            raise ValueError("expected equal positive sample sizes")
        n = totals.pop()
        u = log(2*(k+1)/delta)
        v, b = k/j+1/k, 2*(1/j+1/k)
        radius = sqrt(2*n*v*u) + 2*b*u/3
        if min(map(abs, values)) <= radius:
            raise Uncertain("insufficient evidence for all symbol signs")
    return tuple(1 if v >= 0 else -1 for v in values)


def benchmark(rounds=128, trials=2_000_000, h=6, seed=953, designs=None, delta=None):
    import numpy as np  # only for batched multinomial draws

    results = {}
    paths = list(product((0, 1), repeat=7))
    if designs is None:
        designs = {name: propagation(4, F(1, 5), h, name) for name in ("decision", "rare")}
    for i, (mode, rows) in enumerate(designs.items()):
        rng = np.random.default_rng(seed+i)
        complete = recovered = hits = used = 0
        for _ in range(rounds):
            def measure(t):
                nonlocal used
                used += 1
                hidden = [correct(x, t) for x in range(8)]
                return fit_column(rows, [summary(rows, r, hidden, 0.75, trials, rng)
                                         for r in range(1, 8)], delta=None if delta is None else delta/5)
            try:
                program = invent(8, (0, 1), measure, limit=5)
            except (OverflowError, ValueError):
                program = None
            complete += program is not None
            good = sum((program.run(x, t) if program else -1) == correct(x, t)
                       for t in paths for x in range(8))
            hits += good
            recovered += good == len(paths)*8
        results[mode] = dict(formed=complete, perfect_holdout=recovered,
                             correct=hits, total=rounds*len(paths)*8, columns=used,
                             virtual_jobs=used*7*trials)
    return dict(rounds=rounds, per_projection=trials, max_columns=5, h=h, seed=seed,
                results=results)
