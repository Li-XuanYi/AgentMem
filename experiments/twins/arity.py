"""Arity of blind activation tests after an unseen, uniform common prefix.

The learner controls joint input distributions at public slots. There is no
per-stream flag or inspectable random seed. Only terminal success bits return.
"""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random

from .pulses import absolute, binomial, candidates, hidden, swap
from .trial import World, fresh


def derange_except(m, z):
    if m < 3:
        raise ValueError("a permutation cannot fix exactly one of two points")
    rest = [a for a in range(m) if a != z]
    p = list(range(m))
    for a, b in zip(rest, rest[1:]+rest[:1]):
        p[a] = b
    return p


def align(m, a, c):
    return [(v+c-a) % m for v in range(m)]  # cyclic order of indices only


def identity(m, z):
    if m == 2:
        return (tuple((None, u, v, u ^ v ^ z) for u in range(2) for v in range(2)),)
    p = derange_except(m, z)
    return (tuple((None, x, p[x]) for x in range(m)),)


def equation(m, z, a, b, c, arms):
    # A = P x y, B = P f(x) g(y), C = P f(x).
    # D = P h(x) is optional. B=C forces y=b.
    g = align(m, b, z)
    if arms == 3:
        first = tuple((x, f, f) for x in range(m) for f in range(m)
                      if (x == a) == (f == c) for _ in range(m-1 if x == a else 1))
        return first, tuple((y, g[y], None) for y in range(m))
    if arms != 4:
        raise ValueError("three or four streams required")
    f = align(m, a, c)
    h = derange_except(m, c)
    return (tuple((x, f[x], f[x], h[f[x]]) for x in range(m)),
            tuple((y, g[y], None, None) for y in range(m)))


def law(world, groups, schedule):
    """Exact distribution of final success vectors by a simulator, never the estimator."""
    r = len(schedule[0][0])
    n = len(world.transitions)
    joint = Counter({(s,)*r: 1 for s in range(n)})
    for tick in schedule:
        for col in zip(*tick):
            if col[0] is None:
                assert all(x is None for x in col)
            else:
                assert Counter(col) == Counter({i: len(col)//len(groups)
                                               for i in range(len(groups))})
        new = Counter()
        for states, w in joint.items():
            for indices, freq in Counter(tick).items():
                # Aliases are equivalent. Enumerate their exact mixture if a
                # finite-sample error has grouped distinct roles.
                choices = [(-1,) if i is None else groups[i] for i in indices]
                for es in product(*choices):
                    new[tuple(s if e == -1 else world.transitions[s][e]
                              for s, e in zip(states, es))] += w*freq
        joint = new
    counts = Counter()
    for states, w in joint.items():
        for q in range(world.q):
            counts[tuple(world.answers[s][q] for s in states)] += w
    return {v: Fraction(w, sum(counts.values())) for v, w in counts.items()}


class Aggregate:
    def __init__(self, world, seed, depth=128, raw=False):
        self.world, self.rng = world, Random(seed)
        self.depth, self.raw = depth, raw
        self.trials = Counter()
        self.tasks = self.events = 0

    def count(self, groups, schedule, n, clash=False):
        """Return a single count: mismatched labels, or all actions one correct."""
        r = len(schedule[0][0])
        self.trials[r] += n
        self.tasks += r*n
        self.events += (r*self.depth+sum(x is not None for t in schedule for x in t[0]))*n

        def hit(values):
            return values[0] != values[1] if clash else all(values)

        if not self.raw:
            distribution = law(self.world, groups, schedule)
            probability = sum(v for out, v in distribution.items() if hit(out))
            return binomial(self.rng, n, probability)
        env, rng = self.world, self.rng
        yes = 0
        for _ in range(n):
            states = [env.initial]*r
            for _ in range(self.depth):
                event = rng.randrange(env.k)
                states = [env.transitions[s][event] for s in states]
            for t in schedule:
                for i, label in enumerate(rng.choice(t)):
                    if label is not None:
                        states[i] = env.transitions[states[i]][rng.choice(groups[label])]
            q = rng.randrange(env.q)
            yes += hit(tuple(env.answers[s][q] for s in states))
        return yes


def induce(k, count, arms, repeats):
    groups, single = [], [(i,) for i in range(k)]
    for x in range(k):
        for row in groups:
            if count(single, (swap(k, x, row[0]),), 256, True) == 0:
                row.append(x)
                break
        else:
            groups.append([x])
    m = len(groups)
    if m < 2 or len(set(map(len, groups))) > 1:
        raise ValueError("missing or unbalanced classes")
    if m == 2 and arms < 4:
        raise ValueError("need a fourth arm")
    flags = [z for z in range(m) if count(groups, identity(m, z), 24*m*m)]
    if len(flags) != 1:
        raise ValueError("ambiguous identity")
    z, = flags
    table = [[None]*m for _ in range(m)]
    for a, b in product(range(m), repeat=2):
        if z in (a, b):
            table[a][b] = b if a == z else a
            continue
        if m == 2:  # Unique two-element group once the identity is named.
            table[a][b] = z
            continue
        scores = [count(groups, equation(m, z, a, b, c, arms), repeats) for c in range(m)]
        if scores.count(max(scores)) != 1 or (arms == 4 and sum(x > 0 for x in scores) != 1):
            raise ValueError("inconclusive comparison")
        table[a][b] = scores.index(max(scores))
    rows = tuple(map(tuple, table))
    if (z, rows) not in candidates(rows):
        raise ValueError("inconsistent product table")
    lookup = [next(i for i, group in enumerate(groups) if e in group) for e in range(k)]
    return z, rows, lookup


def two(seed):
    rng = Random(seed)
    symbols = [0, 0, 0, 1, 1, 1]
    rng.shuffle(symbols)
    return World(tuple(tuple(i ^ x for x in symbols) for i in range(2)),
                 ((1, 0), (0, 1)), 0, tuple(symbols))


def run(kind, seed, r, repetitions, raw=False):
    world = two(seed) if kind == "binary" else hidden(kind, seed)
    meter = Aggregate(world, seed+1000, raw=raw)
    z, table, names = induce(world.k, meter.count, r, repetitions)
    # No additional environment access by the learner until this point.
    def sample(rows, n, call):
        s, q, a, paid = next(fresh(world, rows, 500000+seed*1000+call, 1, n))
        return s, q, a ^ (1-paid)
    rows, labels, calls, cost, _ = absolute([(z, table)], names, sample)
    # Verifier only: enumerate all joint reachable states, including rare histories.
    work = [(0, world.initial)]
    for a, b in work:
        for e in range(world.k):
            pair = rows[a][e], world.transitions[b][e]
            if pair not in work:
                work.append(pair)
    return dict(kind=kind, seed=seed, raw=raw, arms=r, trials=dict(meter.trials),
                tasks=meter.tasks, events=meter.events, repetitions=repetitions,
                identified=len(rows), independent=calls, extra_events=cost, identity=z,
                correct=all(labels[a] == world.answers[b] for a, b in work))


def study():
    return ([run(kind, 29500+i, arms, count) for kind, arms, count in (
        ("binary", 4, 192), ("cycle", 3, 2048), ("cycle", 4, 648),
        ("permutations", 3, 24000), ("permutations", 4, 5184)) for i in range(4)]
        + [run("cycle", 29500, 4, 648, raw=True)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf-8")
    print(report, end="")
