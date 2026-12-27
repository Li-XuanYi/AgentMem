"""After discovery, every memory state names a test of the next task.

The compiler gets only learned machines over a shared public alphabet. It need
not know group names, their projections, the new state count or any cocycle.
"""

from collections import deque
from itertools import product
from pathlib import Path
import argparse
import json
from random import Random

from .arity import Aggregate
from .cancel import discover, eight
from .pulses import absolute
from .trial import fresh


def learn(world, seed):
    lab = Aggregate(world, seed+2000, raw=True)
    family, mapping, _ = discover(world.k, lab.count)
    def sample(rows, n, call):
        s, q, a, r = next(fresh(world, rows, seed*1000+900000+call, 1, n))
        return s, q, a ^ (1-r)
    rows, y, jobs, _, _ = absolute(family, mapping, sample, lengths=(128,))
    return rows, y, lab.tasks, jobs


def probes(rows):
    # The current example has one letter per effect. The first row maps
    # events to reached states. Recover each experiment and expose its name.
    m = len(rows)
    symbols = rows[0]
    if sorted(symbols) != list(range(m)):
        raise ValueError("requires one symbol per effect")
    def times(a, b):
        return rows[a][symbols.index(b)]
    for a in range(m):
        inv = next(i for i in range(m) if times(a, i) == 0)
        f = tuple(symbols.index(times(s, a)) for s in symbols)
        g = tuple(symbols.index(times(inv, s)) for s in symbols)
        yield tuple(enumerate(f)), tuple(enumerate(g))


def monitor(rows, world, seed):
    lab = Aggregate(world, seed, raw=True)
    groups = [(i,) for i in range(world.k)]
    failed = [i for i, test in enumerate(probes(rows)) if lab.count(groups, test, 128, True)]
    return failed, lab.tasks


def compile_extension(old, new):
    # Reachable pairs, including shortest words for an information-loss certificate.
    witnesses = {(0, 0): ()}
    work = [(0, 0)]
    bundles = [[] for _ in old]
    for u, v in work:
        bundles[u].append(v)
        for e in range(len(old[u])):
            pair = old[u][e], new[v][e]
            if pair not in witnesses:
                work.append(pair)
                witnesses[pair] = witnesses[u, v]+(e,)
    transitions = {}
    for u, v in work:
        rows = []
        for x, y in zip(old[u], new[v]):
            rows.append(bundles[x].index(y))
        transitions[u, bundles[u].index(v)] = tuple(rows)
    return bundles, transitions, witnesses


def distinguish(rows, actions, a, b):
    queue, seen = deque([(a, b, ())]), {(a, b)}
    while queue:
        u, v, suffix = queue.popleft()
        for q, (x, y) in enumerate(zip(actions[u], actions[v])):
            if x != y:
                return suffix, q
        for e, pair in enumerate(zip(rows[u], rows[v])):
            if pair not in seen:
                seen.add(pair)
                queue.append((*pair, suffix+(e,)))
    return None


def run(seed):
    # Same event naming, two different laws. No shared training trajectories.
    left, right = eight(seed, False), eight(seed, True)
    old, out_a, jobs_a, cal_a = learn(left, seed)
    failures, checks = monitor(old, right, seed+500)
    assert not monitor(old, left, seed+501)[0]
    if not failures:
        raise AssertionError("failed to detect changed multiplication")
    new, out_b, jobs_b, cal_b = learn(right, seed+100)
    buckets, update, witnesses = compile_extension(old, new)
    width = max(map(len, buckets))
    example = None
    for u, vs in enumerate(buckets):
        for v, w in product(vs, repeat=2):
            if w != v:
                suffix, q = distinguish(new, out_b, v, w)
                if suffix and example is None:
                    example = dict(first=witnesses[u, v], second=witnesses[u, w],
                                   continuation=suffix, query=q)
    # Post-hoc structural obstruction, discovered by checking the learned tables.
    def two_steps(rows, s, e):
        return rows[rows[s][e]][e]
    obstruct = [e for e in range(left.k) if all(two_steps(old, s, e) == s for s in range(len(old)))
                and all(two_steps(new, s, e) != s for s in range(len(new)))]
    # Enumerate independence from old state for every binary update on the
    # obstructing event. Either encoding of the new bit is allowed at each state.
    assert width == 2 and all(len(vs) == width for vs in buckets) and obstruct
    assert not any(f[f[0]] == 1 and f[f[1]] == 0 for f in product(range(2), repeat=2))
    # Verify all transitions and all future actions against the original worlds.
    reachable = [(0, 0, 0, 0)]
    for u, bit, a, b in reachable:
        v = buckets[u][bit]
        assert out_a[u] == left.answers[a] and out_b[v] == right.answers[b]
        for e in range(left.k):
            row = old[u][e], update[u, bit][e], left.transitions[a][e], right.transitions[b][e]
            if row not in reachable:
                reachable.append(row)
    rng = Random(20000+seed)
    success = 0
    for _ in range(256):
        u = bit = a = b = 0
        for i in range(2048):
            e = rng.randrange(left.k)
            u, bit = old[u][e], update[u, bit][e]
            a, b = left.transitions[a][e], right.transitions[b][e]
            if i % 32 == 31:
                # Two records can share a byte. This serializes a single nibble.
                packed = ((u << 1) | bit).to_bytes(1, "little")
                u, bit = divmod(packed[0], 2)
        success += int(out_a[u] == left.answers[a] and out_b[buckets[u][bit]] == right.answers[b])
    # Program layout uses the old table and output, the new bit update and
    # two new actions per reachable pair. No stored training probes required.
    old_bits = len(old)*(3*left.k+left.q)
    extra = len(witnesses)*(left.k+right.q)
    return dict(seed=seed, failed=failures, diagnostic_jobs=checks,
                training=[jobs_a, jobs_b], calibration=[cal_a, cal_b],
                old_states=len(old), new_states=len(new), joint=len(witnesses),
                fiber_sizes=list(map(len, buckets)), transitions=len(reachable)*left.k,
                obstruct=obstruct, example=example, correct=success, streams=256, length=2048,
                dense_bits=dict(joint=old_bits+extra, separate=2*old_bits, original=old_bits),
                kept_bits=dict(joint=4, separate=6, original=3))


def study():
    return [run(s) for s in range(29900, 29904)]


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--save", action="store_true")
    report = json.dumps(study(), sort_keys=True, indent=2)+"\n"
    if arg.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf-8")
    print(report, end="")
