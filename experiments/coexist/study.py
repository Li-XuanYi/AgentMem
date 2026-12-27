"""Independent episodes, a fixed pre-write program, and one delayed bit per episode."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
from math import log, sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from .compiler import Contract, Program, catalogue, solve
from .world import family, tiny


@lru_cache(maxsize=None)
def compile_seen(old, seen):
    # A reproducibility/speed cache keyed by the public schema only.
    if not seen:
        return {(): Program(old, tuple((2*c, 2*c+1) for c, in solve(old, 1)))}
    g = Contract(old.n, old.old, seen)
    out = catalogue(g, 2)
    return {s: Program(g, t, seen[0][0]) for s, t in out.items()
            if not any(set(s) < set(other) for other in out)}


def plan(old, seen, job):
    menu = compile_seen(old, seen)
    key = tuple(menu)[job % len(menu)]
    return key, menu[key]


def choose(menu, weights):
    return max(menu, key=lambda s: sum(abs(weights[i]) for i in s))


def sign(x):
    return 1 if x >= 0 else -1


def audit(g):
    tables = catalogue(g, 2)
    old = unseen = resets = changes = 0
    unique_updates = set()
    for table in tables.values():
        p = Program(g, table, g.probes[0][0])
        for i, pair in enumerate(g.old):
            dest = g.old[(i+1) % len(g.old)]
            move = p.replace(pair, dest)
            assert move is not None
            for e, x in enumerate(pair):
                for y, m in enumerate(p.write[x]):
                    assert p.old[i][m] == (1-2*e, y)
                    assert move[m] == p.write[dest[e]][y]
                    old += 1
                    resets += 1
            unique_updates.add(move)
        ref = g.probes[0][0]
        for x in range(g.n):
            if x == ref:
                continue
            for u in (ref, x):
                for y, m in enumerate(p.write[u]):
                    assert p.read((ref, x), m)[1] == y
                    unseen += 1
        for row in p.write:
            for y, m in enumerate(row):
                for k in range(1, 4098):
                    m = p.advance[m]
                    changes += 1
                    assert m == row[2*(y//2) + (y+k) % 2]
    return dict(programs=len(tables), old=old, rewrites=resets,
                distinct_partial_maps=len(unique_updates), open_reads=unseen,
                advances=changes, feasible=list(tables))


def training_episode(g, p, theta, draw):
    # The simulator discards the actual endpoint before delivering the transcript.
    i, e, y, delay, a, uniform = draw
    pair = g.probes[i]
    m = p.write[pair[e]][y]
    for _ in range(delay):
        m = p.advance[m]
    direction, side = p.read(pair, m)
    assert side == 2*(y//2) + (y+delay) % 2
    reward = int(uniform < (1 + a*(1-2*e)*theta[i])/2)
    return pair, m, direction, a, reward


def learn(old, jobs, emit, fixed=False, scramble=False):
    seen = ()
    counts, sums, pooled, direct, visits = (Counter() for _ in range(5))
    for t in range(jobs):
        _, program = plan(old, seen, 0 if fixed else t)
        pair, _, direction, a, reward = emit(program, t)
        if pair not in seen:
            seen = tuple(sorted((*seen, pair)))
        # Use pairs as names so discovery order cannot shift earlier statistics.
        vote = a*(2*reward-1)
        # Independently flip signed contributions, leaving state and cost unchanged.
        if scramble:
            vote *= scramble.choice((-1, 1))
        if direction:
            counts[pair] += 1
            sums[pair] += direction * vote
            pooled[pair] += vote
            direct[pair, direction] += vote
            visits[pair, direction] += 1
    averages = tuple(sums[p]/max(1, counts[p]) for p in seen)
    flat = tuple(pooled[p]/max(1, counts[p]) for p in seen)
    direct = {k: v/visits[k] for k, v in direct.items()}
    return seen, averages, flat, direct, counts


def evaluate(g, theta, seen, p, act):
    # Integrate fresh uniform requests, endpoints, side values and both update
    # parities. The evaluator knows the preference, the action rule does not.
    total = 0
    for i, pair in enumerate(g.probes):
        for e, y, parity in product(range(2), range(4), range(2)):
            m = p.write[pair[e]][y]
            if parity:
                m = p.advance[m]
            direction, side = p.read(pair, m)
            assert side == 2*(y//2) + (y+parity) % 2
            a = act(seen.index(pair), direction) if pair in seen and direction else 1
            total += (1 + a*(1-2*e)*theta[i])/2
    return total / (16*len(g.probes))


def sample(seed, jobs):
    rng = Random(seed)
    theta = list(tuple(permutations((0., .4, .8)))[seed % 6])
    theta = tuple(t*rng.choice((-1, 1)) for t in theta)
    stream = [(rng.randrange(3), rng.randrange(2), rng.randrange(4), rng.randrange(128),
               rng.choice((-1, 1)), rng.random()) for _ in range(jobs)]

    return theta, stream


def trial(g, seed, jobs):
    old = Contract(g.n, g.old, ())
    theta, stream = sample(seed, jobs)

    def emit(p, t):
        return training_episode(g, p, theta, stream[t])

    def score(seen, program, w):
        return evaluate(g, theta, seen, program, lambda i, e: e*sign(w[i]))

    seen, w, flat, direct, counts = learn(old, jobs, emit)
    menu = compile_seen(old, seen)
    best = choose(menu, w)
    p = menu[best]
    out = dict(selected=score(seen, p, w),
               orientation_removed=score(seen, menu[choose(menu, flat)], flat),
               rotate=mean(score(seen, other, w) for other in menu.values()),
               pick_both=int(all(t == 0 or pair in [seen[i] for i in best]
                                 for pair, t in zip(g.probes, theta))),
               observations=sum(counts.values()))
    # A standalone alternative. It makes no assumption of opposite signs.
    scores = [sum(abs(direct.get((pair, e), 0)) for e in (-1, 1)) for pair in seen]
    out["endpoint_policy"] = evaluate(
        g, theta, seen, menu[choose(menu, scores)],
        lambda i, e: sign(direct.get((seen[i], e), 0)))
    # Fixed horizon. Exposure counts depend on requests, never on rewards.
    confident = [abs(v) > sqrt(2*log(2*(old.n-1)/.05)/max(1, counts[pair]))
                 for v, pair in zip(w, seen)]
    out["certified"] = evaluate(
        g, theta, seen, p, lambda i, e: e*sign(w[i]) if confident[i] else 1)
    out["false_certificate"] = int(any(ok and w[i]*theta[g.probes.index(seen[i])] <= 0
                                       for i, ok in enumerate(confident)))
    out["certified_nonzero"] = sum(ok and theta[g.probes.index(pair)] != 0
                                   for pair, ok in zip(seen, confident))
    fixed_seen, fw, *_ = learn(old, jobs, emit, fixed=True)
    out["first_available"] = score(fixed_seen, plan(old, fixed_seen, 0)[1], fw)
    _, shuffled, *_ = learn(old, jobs, emit, scramble=Random(100000+seed))
    out["random_sign"] = score(seen, menu[choose(menu, shuffled)], shuffled)
    out["oracle"] = score(g.probes, compile_seen(old, g.probes)[
        choose(compile_seen(old, g.probes), theta)], theta)
    return out


def study(seeds=120, jobs=384):
    g = tiny()
    rows = [trial(g, s, jobs) for s in range(seeds)]
    summary = {k: round(mean(r[k] for r in rows), 7) for k in rows[0]}
    gaps = {}
    for k in ("first_available", "rotate", "endpoint_policy", "certified", "oracle"):
        vals = [r["selected"]-r[k] for r in rows]
        gaps[k] = dict(mean=round(mean(vals), 7),
                       se=round(stdev(vals)/sqrt(seeds), 7),
                       losses=sum(x < -1e-9 for x in vals))
    return dict(jobs=jobs, seeds=seeds, inputs=g.n, edges=len(g.old),
                audit=audit(g), fully_mutable=list(catalogue(g, 1)),
                product_and_early_read_exact=.5, average=summary, paired=gaps,
                overlap_check=list(catalogue(family(4, ((0, 1, 2), (0, 3))), 2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    result = json.dumps(study(), indent=2, allow_nan=False) + "\n"
    if parser.parse_args().save:
        Path(__file__).with_name("results.json").write_text(result, encoding="utf-8")
    print(result, end="")
