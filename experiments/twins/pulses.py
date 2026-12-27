"""Learn relative products from aggregate disagreements. No observed history flags."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import json
from pathlib import Path
from random import Random

from .trial import World, fresh


def hidden(kind, seed):
    rng = Random(seed)
    if kind == "cycle":
        base = tuple(tuple((i+j) % 3 for j in range(3)) for i in range(3))
    elif kind == "permutations":
        ps = list(permutations(range(3)))
        base = tuple(tuple(ps.index(tuple(b[s] for s in a)) for b in ps) for a in ps)
    else:
        raise ValueError(kind)
    roles = [i % len(base) for i in range(6)]
    rng.shuffle(roles)
    targets = rng.sample(range(len(base)), 2)
    return World(tuple(tuple(row[i] for i in roles) for row in base),
                 tuple(tuple(int(j == t) for t in targets) for j in range(len(base))),
                 0, tuple(roles))


def swap(k, i, j):
    return tuple((x, j if x == i else i if x == j else x) for x in range(k))


def pulse(blocks, left, right):
    # If the left token lies in the selected class, send a uniformly chosen
    # member of the right class. Else draw uniformly outside that class.
    m = len(blocks)
    return tuple((a, b) for i, first in enumerate(blocks) for a in first
                 for j, second in enumerate(blocks) if (i == left) == (j == right)
                 for b in second for _ in range(m-1 if i == left else 1))


def mismatch_probability(world, schedule):
    """Evaluator-side enumeration, without using the contrast formula.

    The shared random prefix ends uniformly for these two environments.
    Compute the pushforward histogram of hidden pairs under the exact schedule.
    """
    n = len(world.transitions)
    counts = Counter({(s, s): 1 for s in range(n)})
    for joint in schedule:
        assert all(Counter(x[j] for x in joint) ==
                   Counter({e: len(joint)//world.k for e in range(world.k)}) for j in (0, 1))
        nxt = Counter()
        for (u, v), count in counts.items():
            for (a, b), freq in Counter(joint).items():
                nxt[world.transitions[u][a], world.transitions[v][b]] += count*freq
        counts = nxt
    wrong = sum(c for (u, v), c in counts.items() for q in range(world.q)
                if world.answers[u][q] != world.answers[v][q])
    return Fraction(wrong, sum(counts.values())*world.q)


def binomial(rng, n, p):
    """Exact integer probability. Use independent bit planes for speed."""
    if not p:
        return 0
    if p == 1:
        return n
    # Bit-parallel uniform integers in [0, denominator). Reject excess draws.
    width, cut = p.denominator.bit_length(), p.numerator
    successes = 0
    while n:
        below, legal, alive = 0, 0, (1 << n)-1
        equal_cut = equal_den = alive
        for i in reversed(range(width)):
            ones = rng.getrandbits(n)
            if (cut >> i) & 1:
                below |= equal_cut & ~ones
                equal_cut &= ones
            else:
                equal_cut &= ~ones
            if (p.denominator >> i) & 1:
                legal |= equal_den & ~ones
                equal_den &= ones
            else:
                equal_den &= ~ones
        successes += below.bit_count()
        n -= legal.bit_count()
    return successes


class Laboratory:
    def __init__(self, world, seed, accelerated=True, depth=128):
        self.env, self.rng = world, Random(seed)
        self.depth = depth
        self.accelerated = accelerated
        self.pairs = self.events = 0

    def count(self, schedule, n):
        # Both policies always take action zero. Their two reward bits differ
        # exactly when their desired actions differ. No other feedback is used.
        env, rng = self.env, self.rng
        self.pairs += n
        self.events += 2*n*(self.depth+len(schedule))
        if self.accelerated:
            return binomial(rng, n, mismatch_probability(env, schedule))
        disagreements = 0
        for _ in range(n):
            a = b = env.initial
            for _ in range(self.depth):
                x = rng.randrange(env.k)
                a = env.transitions[a][x]
                b = env.transitions[b][x]
            for joint in schedule:
                left, right = rng.choice(joint)
                a = env.transitions[a][left]
                b = env.transitions[b][right]
            q = rng.randrange(env.q)
            disagreements += int((env.answers[a][q] == 0) != (env.answers[b][q] == 0))
        return disagreements


def candidates(table):
    # table[a][b] is c such that a*b = c*reference, in anonymous names.
    m = len(table)
    for z in range(m):
        column = [row[z] for row in table]
        if len(set(column)) != m:
            continue
        t = tuple(tuple(column.index(c) for c in row) for row in table)
        if not all(t[z][i] == t[i][z] == i and len(set(t[i])) == m for i in range(m)):
            continue
        if all(t[t[i][j]][k] == t[i][t[j][k]] for i, j, k in product(range(m), repeat=3)):
            yield z, t


def learn(k, count, repetitions):
    blocks = []
    for i in range(k):
        for b in blocks:
            if count((swap(k, i, b[0]),), 256) == 0:
                b.append(i)
                break
        else:
            blocks.append([i])
    m = len(blocks)
    if m < 2 or len(set(map(len, blocks))) != 1:
        raise ValueError("unbalanced or constant response")
    if callable(repetitions):
        repetitions = repetitions(m)
    table = []
    margins = []
    for a in range(m):
        row = []
        for b in range(m):
            second = pulse(blocks, b, 0)
            counts = [count((pulse(blocks, a, c), second), repetitions) for c in range(m)]
            best, runner = sorted(counts)[:2]
            if runner == best:
                raise ValueError("ambiguous estimates")
            row.append(counts.index(best))
            margins.append(runner-best)
        table.append(tuple(row))
    lookup = [next(i for i, group in enumerate(blocks) if e in group) for e in range(k)]
    return blocks, tuple(table), list(candidates(table)), lookup, min(margins)


def absolute(family, lookup, sample, lengths=(128, 129), limit=4096):
    # Each candidate is tested on its own fresh, independent jobs. Charge all
    # failed candidates. No feedback is reused across different interpreters.
    calls = events = 0
    for z, t in family:
        order = [z]+[i for i in range(len(t)) if i != z]
        rows = tuple(tuple(order.index(t[s][e]) for e in lookup) for s in order)
        fixed = [[None]*2 for _ in rows]
        cells = set()
        for j in range(limit):
            n = lengths[j % len(lengths)]
            s, q, y = sample(rows, n, calls)
            calls += 1
            events += n
            if fixed[s][q] not in (None, y):
                break
            fixed[s][q] = y
            cells.add((s, q, n))
            if len(cells) == 2*len(lengths)*len(rows):
                return rows, tuple(map(tuple, fixed)), calls, events, z
    raise ValueError("no consistent calibrated program")


def run(kind, seed, accelerated=True):
    env = hidden(kind, seed)
    lab = Laboratory(env, seed+1000, accelerated)
    repetitions = 2048 if kind == "cycle" else 120000
    def sample(rows, n, call):
        s, q, a, r = next(fresh(env, rows, seed*10000+call, 1, n))
        return s, q, a ^ (1-r)
    out = dict(kind=kind, seed=seed, accelerated=accelerated, trials_per_entry=repetitions)
    try:
        groups, table, family, lookup, gap = learn(env.k, lab.count, repetitions)
        out.update(groups=len(groups), laws=len(family), margin=gap)
        rows, ans, calls, events, z = absolute(family, lookup, sample)
    except ValueError as e:
        return dict(out, reject=str(e), pairs=lab.pairs, events=lab.events)
    # Verifier only: check all reachable state pairs for all future strings.
    work = [(0, env.initial)]
    seen = set(work)
    for u, v in work:
        for e in range(env.k):
            pair = rows[u][e], env.transitions[v][e]
            if pair not in seen:
                seen.add(pair)
                work.append(pair)
    out.update(pairs=lab.pairs, events=lab.events, independent=calls, extra_events=events,
               reachable_pairs=len(work), correct=all(ans[u] == env.answers[v] for u, v in work),
               active_bits=(len(rows)-1).bit_length())
    if seed == 29000:
        out.update(grouping=groups, relative=table, identity=z, updates=rows, actions=ans)
    return out


def study():
    return [run(kind, seed) for kind in ("cycle", "permutations")
            for seed in range(29000, 29008)] + [run("cycle", 29000, False)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    raw = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(raw, encoding="utf-8")
    print(raw, end="")
