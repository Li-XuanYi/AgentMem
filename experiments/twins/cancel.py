"""Recover an update table from the joint terminal tests that never disagree."""

import argparse
from itertools import permutations, product
from functools import lru_cache
from math import ceil, log
from pathlib import Path
import json
from random import Random

from .arity import Aggregate, identity, two
from .pulses import absolute, hidden, swap
from .trial import World, fresh


def after(p, q):
    return tuple(q[i] for i in p)


def uniform_order(p):
    remaining = set(range(len(p)))
    sizes = set()
    while remaining:
        t = min(remaining)
        size = 0
        while t in remaining:
            remaining.remove(t)
            size += 1
            t = p[t]
        sizes.add(size)
    return sizes.pop() if len(sizes) == 1 else 0


def commuting(f, d):
    # g must map each f-cycle onto another cycle, up to a phase.
    m = len(f)
    def fill(p, unused):
        if not unused:
            yield tuple(p)
            return
        start = p.index(None)
        for dest in sorted(unused):
            a, b = start, dest
            rest, q = unused.copy(), p.copy()
            for _ in range(d):
                q[a] = b
                rest.remove(b)
                a, b = f[a], f[b]
            yield from fill(q, rest)
    yield from fill([None]*m, set(range(m)))


def pool(m):
    # Generate candidate tests only, not multiplication tables.
    by_order = {}
    for p in permutations(range(m)):
        d = uniform_order(p)
        if d > 1:
            by_order.setdefault(d, []).append(p)
    for d, perms in sorted(by_order.items()):
        allowed = set(perms)
        for f in perms:
            for g in sorted(commuting(f, d)):
                if g in allowed:
                    yield f, g


@lru_cache(maxsize=1)
def proposals(m):
    return tuple(pool(m))


def closure(m, known, proposal, refuted):
    # Both projections of a valid subgroup act freely. Left and right
    # translations commute, even when the underlying group is nonabelian.
    gens = sorted(known | {proposal})
    group = set(known)
    queue = list(gens)
    for item in queue:
        if item in group:
            continue
        f, g = item
        if item in refuted or any(
                f[0] == a[0] or g[0] == b[0] or after(f, b) != after(b, f)
                or after(g, a) != after(a, g) for a, b in group):
            return None
        group.add(item)
        for u, v in gens:
            queue.append((after(f, u), after(g, v)))
        # New generators must also multiply previously installed elements.
        if item == proposal:
            for u, v in known:
                queue.append((after(u, f), after(v, g)))
    if m % len(group):
        return None
    return group


def materialize(m, group):
    if len(group) != m:
        raise ValueError("missing compensations")
    for z in range(m):
        # Match each potential generator to the experiment which sends z to it.
        column = {f[z]: (f, g) for f, g in group}
        t = tuple(tuple(column[j][0][i] for j in range(m)) for i in range(m))
        if all(t[j][column[j][1][y]] == y for j, y in product(range(m), repeat=2)):
            yield z, t


def split(k, count, risk, judge=None):
    single = [(e,) for e in range(k)]
    groups = []
    threshold = ceil(k*k/4*log(3*k*k/risk))
    for e in range(k):
        for block in groups:
            test = (swap(k, e, block[0]),)
            different = (judge.pair(single, test, 4/k**2, risk/(3*k*k)) if judge else
                         any(count(single, test, 1, True) for _ in range(threshold)))
            if not different:
                block.append(e)
                break
        else:
            groups.append([e])
    if len(groups) < 2 or len(set(map(len, groups))) != 1:
        raise ValueError("unbalanced effects")
    return groups


def discover(k, count, risk=.01, judge=None, compose=True):
    groups = split(k, count, risk, judge)
    m = len(groups)
    lookup = tuple(next(i for i, g in enumerate(groups) if e in g) for e in range(k))
    unit = tuple(range(m))
    known, refuted = {(unit, unit)}, set()
    trace = []
    tests = proposals(m)
    limit = ceil(m*m/4*log(3*len(tests)/risk))
    negative = structural = inferred = 0
    for f, g in tests:
        if len(known) == m:
            break
        if (f, g) in known:
            continue
        more = (closure(m, known, (f, g), refuted) if compose else known | {(f, g)})
        if more is None:
            structural += 1
            continue
        protocol = (tuple(enumerate(f)), tuple(enumerate(g)))
        reject = (judge.pair(groups, protocol, 4/m**2, risk/(3*len(tests))) if judge else
                  any(count(groups, protocol, 1, True) for _ in range(limit)))
        if reject:
            refuted.add((f, g))
            negative += 1
        else:
            inferred += len(more)-len(known)-1
            known = more
            trace.append(dict(first=f, second=g, resulting_size=len(known)))
    possible = list(materialize(m, known))
    origins = [z for z, _ in possible]
    if len(possible) > 1:
        trials = ceil((8 if m == 2 else m*m)*log(3*len(possible)/risk))
        per_test = risk/(3*len(possible))
        def hit(z):
            plan = identity(m, z)
            return judge.anchor(groups, plan, per_test) if judge else count(groups, plan, trials)
        possible = [(z, t) for z, t in possible if hit(z)]
    if len(possible) != 1:
        raise ValueError("no unique coordinate origin")
    audit = dict(pool=len(tests), limit=limit, negative=negative, structural=structural,
                 inferred=inferred, generators=trace, origins=origins, classes=groups)
    return possible, lookup, audit


def four(seed, xor=False):
    rng = Random(seed)
    roles = rng.sample(range(4), 4)
    add = (lambda x, y: x ^ y) if xor else (lambda x, y: (x+y) % 4)
    return World(tuple(tuple(add(x, y) for y in roles) for x in range(4)),
                 tuple((int(x == 2), int(x == 3)) for x in range(4)), 0, tuple(roles))


def eight(seed, quaternion):
    # Elements r^i s^j with r^4=1, s r = r^{-1}s.
    # s^2=1 for the square symmetries, s^2=r^2 for the quaternion group.
    def multiply(x, y):
        i, j = x % 4, x // 4
        k, t = y % 4, y // 4
        return (i + (-k if j else k) + 2*int(quaternion)*j*t) % 4 + 4*(j ^ t)
    roles = Random(seed).sample(range(8), 8)
    return World(tuple(tuple(multiply(x, y) for y in roles) for x in range(8)),
                 tuple((int(x == 5), int(x == 6)) for x in range(8)), 0, tuple(roles))


def run(name, seed, compose=True):
    if name == "binary":
        world = two(seed)
    elif name in ("dihedral", "quaternion"):
        world = eight(seed, name == "quaternion")
    elif name in ("square", "four"):
        world = four(seed, name == "square")
    else:
        world = hidden(name, seed)
    meter = Aggregate(world, seed+2000, raw=True)
    family, lookup, info = discover(world.k, meter.count, compose=compose)

    def sample(rows, length, call):
        s, q, a, success = next(fresh(world, rows, 900000+seed*1000+call, 1, length))
        return s, q, a ^ (1-success)

    rows, answers, calls, events, z = absolute(family, lookup, sample, lengths=(128,))
    work = [(0, world.initial)]
    for x, y in work:
        for a in range(world.k):
            pair = rows[x][a], world.transitions[y][a]
            if pair not in work:
                work.append(pair)
    return dict(name=name, seed=seed, raw=True, tasks=meter.tasks, events=meter.events,
                trials=dict(meter.trials), calibration=calls, calibration_events=events,
                identity=z, correct=all(answers[x] == world.answers[y] for x, y in work),
                states=len(rows), reachable_pairs=len(work), audit=info)


def study(extended=False):
    kinds = ("dihedral", "quaternion") if extended else (
        "binary", "cycle", "permutations", "four", "square")
    return [run(kind, 29900+i) for kind in kinds for i in range(4)]


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--save", action="store_true")
    arg.add_argument("--eight", action="store_true")
    options = arg.parse_args()
    report = json.dumps(study(options.eight), indent=2, sort_keys=True)+"\n"
    if options.save:
        path = "eight.json" if options.eight else "cancel.json"
        Path(__file__).with_name(path).write_text(report, encoding="utf-8")
    print(report, end="")
