"""Unpaired, one-pass long tasks. Only the independent evaluator retains seeds."""

import json
from random import Random
from .machine import Machine, Version, columns, dot, pair


def reference(events, w, d):
    """Evaluator only, direct rule on the uncompressed stream."""
    p = answer = 0
    table = columns(w, d)
    for j in events:
        answer ^= dot(p, table[j]) ^ ((w >> (d*d + j)) & 1)
        p ^= 1 << j
    return answer


def rule(d, rng, width):
    # A composition of independently drawn latent writers and future readers.
    w = 0
    for _ in range(width):
        writer, reader = rng.randrange(1, 1 << d), rng.randrange(1, 1 << d)
        for j in range(d):
            if (reader >> j) & 1:
                w ^= writer << (d*j)
    return w


def stream(seed, d, size):
    rng = Random(seed)
    for _ in range(size):
        yield rng.randrange(d)


def checkpoint(states, width):
    if any(s < 0 or s >= (1 << width) for s in states):
        raise ValueError("bad checkpoint")
    word = sum(s << (i * width) for i, s in enumerate(states))
    return word.to_bytes((len(states) * width + 7) // 8, "little")


def restore(blob, n, width):
    word = int.from_bytes(blob, "little")
    return [(word >> (i*width)) & ((1 << width) - 1) for i in range(n)]


def storage(version, g, n):
    # Shared fixed interpreter and d. Persist the equations in insertion
    # order. Recomputable lookup tables are transient. No histories needed.
    c = version.constraints.basis
    w = version.d**2 + 1
    rows = sum(((row << 1) | ((version.rhs >> i) & 1)) << (i*w)
               for i, row in enumerate(c))
    source = (version.d.to_bytes(2, "little") + len(c).to_bytes(2, "little")
              + rows.to_bytes((w*len(c)+7)//8, "little"))
    return len(source), len(source) + (n*g.width + 7)//8


def live(seed, d=6, count=64, chunk=128, probe_length=512):
    rng = Random(seed)
    true = rule(d, rng, seed % 3 + 1)
    version = Version(d)
    g = Machine(d, version.programs())
    states = [0] * count
    costs = [storage(version, g, count)]
    widths = [g.width]
    steps = 0

    def segment(j, i):
        return stream(1_000_000 * (seed+1) + i * count + j, d, chunk)

    while len(version.programs()) > 1:
        if steps >= 3 * d*d:
            raise RuntimeError("insufficient information")
        states = [g.run(segment(j, steps), s) for j, s in enumerate(states)]
        blob = checkpoint(states, g.width)
        del states
        # Disjoint completed task. No alternate continuation is ever acquired.
        key = 100_000_000 + 1000*seed + steps
        length = probe_length + steps % 4
        state = g.run(stream(key, d, length))
        a = rng.randrange(2)
        reward = int(a == reference(stream(key, d, length), true, d))
        useful = version.observe(g, state, a, reward)
        states = restore(blob, count, g.width)
        if useful:
            new = Machine(d, version.programs())
            states = [g.migrate(s, new) for s in states]
            g = new
        costs.append(storage(version, g, count))
        widths.append(g.width)
        steps += 1

    learned, = version.programs()
    assert learned == true
    hit = reset = fixed = witness = 0
    full = Machine(d, Version(d).programs())
    for j, state in enumerate(states):
        # Offline checks only. No replay result is provided to the agent.
        def prefix():
            for i in range(steps):
                yield from segment(j, i)
        assert state == g.run(prefix())
        suffix = tuple(segment(j, steps))
        def complete():
            yield from prefix()
            yield from suffix
        target = reference(complete(), true, d)
        hit += g.answer(g.run(suffix, state), learned) == target
        reset += g.answer(g.run(suffix), learned) == target
        fixed += full.answer(full.run(complete()), learned) == target
        test = g.shortest_test(state, 0)
        if test is not None:
            w, tail = test
            def challenged():
                yield from prefix()
                yield from tail
            assert reference(challenged(), w, d) != reference(tail, w, d)
            witness += 1
    return dict(seed=seed, d=d, tasks=count, episodes=steps, active_length=(steps+1)*chunk,
                informative=len(version.constraints.basis), onset=widths[0], final=widths[-1],
                first_release=next((i for i, x in enumerate(widths) if x < widths[0]), None),
                widths=widths, shared=costs[-1][0], end_bytes=costs[-1][1],
                peak_bytes=max(x[1] for x in costs), static_end=costs[-1][0]+(count*widths[0]+7)//8,
                integrated_bytes=sum(c[1] for c in costs),
                static_integrated=sum(c[0]+(count*widths[0]+7)//8 for c in costs),
                hit=hit, static=fixed, reset=reset, tests=witness)


def groups(k=4, m=8):
    # Each candidate uses its own group of m writer directions and one tag.
    d = k*m + m+k
    rules = {}
    for i in range(k):
        for j in range(k):
            rules[i, j] = (sum(pair(i*m+t, k*m+t, d) for t in range(m))
                           ^ pair(i*m, k*m+m+j, d))
    return d, rules


def pilot(k, m, axis, pos):
    # Equal length independent jobs; pad with reads after all writers.
    if axis == "group":
        return (tuple(i*m for i in range(k) if (i >> pos) & 1)
                + (k*m,) + (k*m+1,)*(k-1))
    return (tuple(i*m for i in range(k))
            + tuple(k*m+m+j for j in range(k) if (j >> pos) & 1))


def schedule(k=4, m=8, release=True):
    d, rules = groups(k, m)
    candidates = list(rules.values())
    chosen, costs = [], [Machine(d, candidates).width]
    for pos in range(k.bit_length()-1):
        options = []
        for axis in ("group", "tag"):
            job = pilot(k, m, axis, pos)
            branches = [[w for w in candidates if reference(job, w, d) == b] for b in (0, 1)]
            assert len(branches[0]) == len(branches[1])
            worst = max(Machine(d, branch).width for branch in branches)
            options.append((worst, axis, job, branches))
        # A fixed tag-first tie break is an entropy-optimal comparator.
        cost, axis, job, branches = min(options, key=lambda o: o[0]) if release else options[1]
        action = pos % 2
        true = rules[k-1, 0]
        success = int(action == reference(job, true, d))
        candidates = branches[int(action == success)]
        chosen.append(axis)
        costs.append(cost)
    return dict(k=k, m=m, chosen=chosen, states=costs, remaining=len(candidates))


def run():
    return dict(live=[live(i) for i in range(9)],
                scheduling=[schedule(k, 2*k, choose) for k in (2, 4, 8) for choose in (True, False)])


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
