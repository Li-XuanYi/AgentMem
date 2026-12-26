"""Exact state counts and finite tests for pooled requests, Python 3.10+, stdlib only.

The recorder interface is cold_start -> push* -> decode. A Plan is static.
The only object carried forward by push is a single mixed-radix integer.
"""
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import isqrt, prod
from pathlib import Path
from random import Random


def require(ok, description):
    if not ok:
        raise ValueError(description)


def vectors(p, size):
    return product(range(p), repeat=size)


def columns(matrix, indices):
    return tuple(tuple(row[i] for i in indices) for row in matrix)


def mv(matrix, vector, p):
    return tuple(sum(a * x for a, x in zip(row, vector, strict=True)) % p
                 for row in matrix)


def reduce_rows(matrix, p, track=False):
    """Return RREF, pivot columns and, optionally, the left multiplier."""
    m = len(matrix)
    n = len(matrix[0]) if m else 0
    rows = [list(row) + ([int(i == j) for j in range(m)] if track else [])
            for i, row in enumerate(matrix)]
    piv = []
    for j in range(n):
        k = len(piv)
        i = next((i for i in range(k, m) if rows[i][j]), None)
        if i is None:
            continue
        rows[k], rows[i] = rows[i], rows[k]
        inv = pow(rows[k][j], -1, p)
        rows[k] = [x * inv % p for x in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[j]:
                rows[i] = [(x - row[j] * y) % p for x, y in zip(row, rows[k])]
        piv.append(j)
    return (tuple(tuple(row[:n]) for row in rows[:len(piv)]), tuple(piv),
            tuple(tuple(row[n:]) for row in rows[:len(piv)]) if track else ())


def rank(matrix, p):
    return len(reduce_rows(matrix, p)[1])


@dataclass(frozen=True)
class Family:
    p: int
    requests: tuple

    def __post_init__(self):
        p = self.p
        require(p > 2 and all(p % q for q in range(2, isqrt(p) + 1)), "odd prime")
        matrices = tuple(tuple(tuple(a % p for a in row) for row in A)
                         for A in self.requests)
        object.__setattr__(self, "requests", matrices)
        require(self.stack and all(len(row) == self.n for row in self.stack),
                "at least one row, same number of columns")
        require(all(rank(A, p) == len(A) for A in matrices), "full row rank")

    @property
    def stack(self):
        return sum(self.requests, ())

    @property
    def n(self):
        return len(self.stack[0])

    @property
    def active(self):
        return tuple(i for i in range(self.n) if any(row[i] for row in self.stack))

    def supports(self, T):
        return all(rank(columns(A, T), self.p) == len(A) for A in self.requests)


def optimize(family, brute=False):
    """Subset DP with integer costs. Also solve two constrained baselines."""
    p, A, active = family.p, family.stack, family.active
    b = len(active)
    full = (1 << b) - 1
    sets = [tuple(i for k, i in enumerate(active) if mask >> k & 1)
            for mask in range(full + 1)]
    ranks = [rank(columns(A, S), p) for S in sets]
    valid = [m for m, S in enumerate(sets) if family.supports(S)]
    fixed = [(2 ** len(S)) * p ** r for S, r in zip(sets, ranks)]
    free = [x // 2 for x in fixed]

    def splits(m):
        bit = m & -m
        tail = m ^ bit
        sub = tail
        while True:
            yield bit | sub, tail ^ sub
            if sub == 0:
                break
            sub = (sub - 1) & tail

    @lru_cache(None)
    def best(m):
        if not m:
            return 1, ()
        return min((free[s] * cost, (s,) + parts)
                   for s, rest in splits(m) for cost, parts in (best(rest),))

    optimum, t, parts = min((fixed[t] * cost, t, parts)
                            for t in valid for cost, parts in (best(full ^ t),))
    tau = min(len(sets[m]) for m in valid)
    result = dict(p=p, b=b, stacked_rank=ranks[full], admissible_T=len(valid),
                  T=sets[t], B=tuple(sets[m] for m in parts),
                  block_ranks=tuple(ranks[m] for m in (t,) + parts),
                  optimum=optimum, full_orientation=fixed[full], tau=tau,
                  independent=(2 ** tau) * p ** b,
                  singleton_B=min(fixed[m] * p ** (b - len(sets[m])) for m in valid),
                  full_history_group=(2 * p) ** b)
    if brute:
        # Enumerate set partitions by inserting the next column, independently of DP.
        def partitions(mask):
            if not mask:
                yield ()
                return
            bit = mask & -mask
            for blocks in partitions(mask ^ bit):
                yield (bit,) + blocks
                for j, s in enumerate(blocks):
                    yield blocks[:j] + (bit | s,) + blocks[j + 1:]

        costs = Counter(fixed[m] * prod(free[s] for s in blocks)
                        for m in valid for blocks in partitions(full ^ m))
        require(min(costs) == optimum, "partition cross-check")
        result.update(feasible_partitions=sum(costs.values()), optima=costs[optimum],
                      cheapest_costs=sorted(costs.items())[:5])
    return result


@dataclass(frozen=True)
class Solver:
    reduced: tuple
    pivot: tuple
    multiplier: tuple
    free: tuple

    @classmethod
    def make(cls, A, n, p):
        R, pivot, L = reduce_rows(A, p, track=True)
        require(len(pivot) == len(A), "solver needs full row rank")
        return cls(R, pivot, L, tuple(i for i in range(n) if i not in pivot))

    def sample(self, rhs, draws, p):
        x = [0] * (len(self.free) + len(self.pivot))
        for i in self.free:
            x[i] = next(draws)
        for i, row, z in zip(self.pivot, self.reduced, mv(self.multiplier, rhs, p)):
            x[i] = (z - sum(row[k] * x[k] for k in self.free)) % p
        return x


@dataclass(frozen=True)
class Block:
    coords: tuple
    floating: bool
    R: tuple  # A_S = D R. Store only the R coordinates of a right-hand side.
    D: tuple  # Split D by request.
    solvers: tuple
    stride: int
    size: int
    offset: int

    def pack(self, signs, rhs, p):
        value = 0
        for v in reversed(rhs):
            value = p * value + v
        for s in reversed(signs[int(self.floating):]):
            value = 2 * value + int(s < 0)
        return value

    def unpack(self, state, p):
        value = state // self.stride % self.size
        signs = [1] if self.floating else []
        while len(signs) < len(self.coords):
            value, bit = divmod(value, 2)
            signs.append(1 - 2 * bit)
        rhs = []
        for _ in self.R:
            value, a = divmod(value, p)
            rhs.append(a)
        return signs, rhs


@dataclass(frozen=True)
class Plan:
    p: int
    arities: tuple
    blocks: tuple
    lookup: tuple
    inactive: tuple
    public_len: int
    size: int

    def fresh_len(self, j):
        return len(self.lookup) - self.arities[j] - self.public_len


def compile_plan(family, T, Bs):
    """0-based original columns. Inactive columns are automatically passed through."""
    parts = (tuple(T),) + tuple(tuple(B) for B in Bs)
    require(all(parts[1:]) and tuple(sorted(sum(parts, ()))) == family.active,
            "T and nonempty Bs must partition all active coordinates")
    require(family.supports(parts[0]), "T must span every request separately")
    p, stride, offset = family.p, 1, 0
    lookup = [None] * family.n
    blocks = []
    for k, S in enumerate(parts):
        floating = k > 0
        R, pivot, _ = reduce_rows(columns(family.stack, S), p)
        D = tuple(columns(A, [S[i] for i in pivot]) for A in family.requests)
        solvers = ((Solver.make(R, len(S), p),) if floating else
                   tuple(Solver.make(columns(A, S), len(S), p) for A in family.requests))
        size = 2 ** (len(S) - int(floating)) * p ** len(R)
        block = Block(S, floating, R, D, solvers, stride, size, offset)
        for r, i in enumerate(S):
            lookup[i] = (block, r)
        blocks.append(block)
        stride *= size
        if floating:
            offset += len(R)
    return Plan(p, tuple(map(len, family.requests)), tuple(blocks), tuple(lookup),
                tuple(i for i, slot in enumerate(lookup) if slot is None), offset, stride)


def field_word(word, n, p):
    return len(word) == n and all(0 <= x < p and isinstance(x, int) for x in word)


def cold_start(plan, public):
    require(field_word(public, plan.public_len, plan.p), "public tape")
    return sum(B.stride * B.pack([1] * len(B.coords),
                                 public[B.offset:B.offset + len(B.R)], plan.p)
               for B in plan.blocks[1:])


def push(plan, state, event):
    """Event (i,a,c) renames only address i as y <- a*y+c."""
    i, a, c = event
    require(0 <= state < plan.size and 0 <= i < len(plan.lookup) and a in (-1, 1),
            "invalid state/event")
    slot = plan.lookup[i]
    if slot is None:
        return state
    B, k = slot
    s, q = B.unpack(state, plan.p)
    s[k] *= a
    q = [(v + s[k] * c * row[k]) % plan.p for v, row in zip(q, B.R)]
    if B.floating and s[0] < 0:
        s = [-x for x in s]
        q = [-x % plan.p for x in q]
    old = state // B.stride % B.size
    return state + (B.pack(s, q, plan.p) - old) * B.stride


def decode(plan, state, j, z, public, fresh):
    """A deterministic function of the state, late query, and two independent tapes."""
    p = plan.p
    require(0 <= state < plan.size and 0 <= j < len(plan.arities)
            and field_word(z, plan.arities[j], p)
            and field_word(public, plan.public_len, p)
            and field_word(fresh, plan.fresh_len(j), p), "invalid decoder input")
    y = [0] * len(plan.lookup)
    draws = iter(fresh)
    for i in plan.inactive:
        y[i] = next(draws)
    residual = list(z)
    for B in plan.blocks[1:]:
        s, q = B.unpack(state, p)
        u = B.solvers[0].sample(q, draws, p)
        for i, sig, v in zip(B.coords, s, u):
            y[i] = sig * v % p
        draw = public[B.offset:B.offset + len(B.R)]
        residual = [(v - w) % p for v, w in zip(residual, mv(B.D[j], draw, p))]
    T = plan.blocks[0]
    s, q = T.unpack(state, p)
    rhs = [(v + w) % p for v, w in zip(residual, mv(T.D[j], q, p))]
    u = T.solvers[j].sample(rhs, draws, p)
    for i, sig, v in zip(T.coords, s, u):
        y[i] = sig * v % p
    return tuple(y)


def powerset_rows(p, n):
    """Distinct nonzero row spaces represented by their unique RREF."""
    points = tuple(vectors(p, n))
    lines = sorted({reduce_rows((row,), p)[0][0] for row in points if any(row)})
    return tuple(sorted({reduce_rows(rows, p)[0]
                         for m in range(1, n + 1) for rows in combinations(lines, m)}))


def all_subgroups(p, n):
    """Generic Cayley table and closure from generators. No structural assumptions."""
    points = tuple(vectors(p, n))
    index = {x: i for i, x in enumerate(points)}
    group = tuple(product(product((1, -1), repeat=n), points))
    ids = {g: i for i, g in enumerate(group)}

    def act(g, x):
        s, t = g
        return tuple((a * v + c) % p for a, c, v in zip(s, t, x))

    def compose(g, h):
        return ids[tuple(a * b for a, b in zip(g[0], h[0])), act(g, h[1])]

    mul = tuple(tuple(compose(g, h) for h in group) for g in group)
    perms = tuple(tuple(index[act(g, x)] for x in points) for g in group)
    unit = frozenset((0,))
    known = {unit}
    queue = [(unit, ())]
    universe = set(range(len(group)))
    for H, generators in queue:
        todo = universe.difference(H)
        while todo:
            x = min(todo)
            # All xh with h in H extend H to the same subgroup.
            coset = [mul[x][h] for h in H]
            todo.difference_update(coset)
            new = generators + (x,)
            rows = [mul[k] for k in new]
            closure = set(H)
            closure.update(coset)
            for a in coset:
                for row in rows:
                    k = row[a]
                    if k not in closure:
                        closure.add(k)
                        coset.append(k)
            K = frozenset(closure)
            if K not in known:
                known.add(K)
                queue.append((K, new))
    return points, perms, known


def subgroup_check(p, n, max_requests):
    """Check (3) directly by testing constancy of each request on each orbit."""
    points, perms, subgroups = all_subgroups(p, n)
    mats = powerset_rows(p, n)
    values = [tuple(mv(A, x, p) for x in points) for A in mats]
    covered = {}
    for H in subgroups:
        todo = set(range(len(points)))
        orbits = []
        while todo:
            i = min(todo)
            orbit = {perms[h][i] for h in H}
            todo.difference_update(orbit)
            orbits.append(orbit)
        mask = 0
        for k, value in enumerate(values):
            reachable = set()
            for orbit in orbits:
                z = value[next(iter(orbit))]
                if all(value[i] == z for i in orbit):
                    reachable.add(z)
            if len(reachable) == p ** len(mats[k]):
                mask |= 1 << k
        cost = len(perms) // len(H)
        covered[mask] = min(cost, covered.get(mask, cost))
    counts = {}
    for m in range(1, min(len(mats), max_requests) + 1):
        count = 0
        for ids in combinations(range(len(mats)), m):
            wanted = sum(1 << k for k in ids)
            oracle = min(v for mask, v in covered.items() if mask & wanted == wanted)
            family = Family(p, tuple(mats[k] for k in ids))
            formula = optimize(family)["optimum"]
            require(oracle == formula, (p, n, family, oracle, formula))
            count += 1
        counts[m] = count
    return dict(p=p, n=n, group_order=len(perms), subgroups=len(subgroups),
                subgroup_orders=dict(sorted(Counter(map(len, subgroups)).items())),
                distinct_requests=len(mats), families_by_size=counts,
                comparisons=sum(counts.values()), mismatches=0)


def reference(n, p, stream):
    """Private to the verifier. The recorder and decoder never receive this."""
    s, t = [1] * n, [0] * n
    for i, a, c in stream:
        s[i], t[i] = a * s[i], (a * t[i] + c) % p
    return tuple(s), tuple(t)


def pullback(g, y, p):
    s, t = g
    return tuple(a * (v - c) % p for a, c, v in zip(s, t, y))


def invariant(plan, state, public, g):
    """Recompute the packed state directly from the composite map."""
    s, t = g
    value = 0
    for B in plan.blocks:
        flip = s[B.coords[0]] if B.floating else 1
        signs = [flip * s[i] for i in B.coords]
        q = mv(B.R, [s[i] * t[i] for i in B.coords], plan.p)
        init = public[B.offset:B.offset + len(B.R)] if B.floating else [0] * len(q)
        rhs = [flip * (x + v) % plan.p for x, v in zip(q, init)]
        value += B.stride * B.pack(signs, rhs, plan.p)
    require(value == state and 0 <= state < plan.size, "packed-state invariant")


def sweep(family, plan, streams, queries):
    """For each fixed stream, j and z, enumerate all tapes and require a bijection."""
    p = family.p
    decoded = total = words = 0
    seen_states = set()
    tapes = tuple(vectors(p, plan.public_len))
    for stream in streams:
        words += 1
        g = reference(family.n, p, stream)
        snapshots = []
        for public in tapes:
            state = cold_start(plan, public)
            for e in stream:
                state = push(plan, state, e)
            invariant(plan, state, public, g)
            snapshots.append((public, state))
            seen_states.add(state)
        for j, z in queries:
            A = family.requests[j]
            seen = set()
            for public, state in snapshots:
                for fresh in vectors(p, plan.fresh_len(j)):
                    y = decode(plan, state, j, z, public, fresh)
                    x = pullback(g, y, p)
                    require(mv(A, x, p) == z and x not in seen, "fiber bijection")
                    seen.add(x)
                    decoded += 1
            require(len(seen) == p ** (family.n - len(A)), "fiber size")
            total += 1
    return dict(states=plan.size, observed_states=len(seen_states), words=words,
                fixed_fibers=total, decodes=decoded, wrong_or_duplicate=0)


def tiny_sweeps():
    data = []
    for n, matrices, partitions in (
        (3, (((1, 1, 0),), ((1, 0, 1),)),
         [((0,), ((1, 2),)), ((0,), ((1,), (2,))),
          ((1, 2), ((0,),)), ((0, 1), ((2,),)), ((0, 2), ((1,),)),
          ((0, 1, 2), ())]),
        (4, (((1, 1, 1, 0),), ((1, 0, 0, 1),)),
         [((0,), ((1, 2), (3,)))]),
    ):
        F = Family(3, matrices)
        opt = optimize(F, brute=True)
        if n == 3:
            require(len(partitions) == opt["feasible_partitions"], "complete sweep")
        for T, Bs in partitions:
            plan = compile_plan(F, T, Bs)
            streams = (tuple((i, s, t) for i, (s, t) in enumerate(g))
                       for g in product(tuple(product((1, -1), range(F.p))), repeat=n))
            queries = tuple((j, z) for j, A in enumerate(F.requests)
                            for z in vectors(F.p, len(A)))
            result = sweep(F, plan, streams, queries)
            require(result["states"] == result["observed_states"], "reachability")
            edges = 0
            public = tuple((1 + i) % F.p for i in range(plan.public_len))
            for g in product(tuple(product((1, -1), range(F.p))), repeat=n):
                stream = tuple((i, s, t) for i, (s, t) in enumerate(g))
                state = cold_start(plan, public)
                for e in stream:
                    state = push(plan, state, e)
                for e in product(range(n), (1, -1), range(F.p)):
                    actual = push(plan, state, e)
                    invariant(plan, actual, public, reference(n, F.p, stream + (e,)))
                    edges += 1
            data.append(dict(n=n, T=T, B=Bs, all_one_step_extensions=edges, **result))
    return data


def workflow():
    F = Family(5, (
        ((1, 0, 1, 0, 1, 0, 0, 0, 0), (0, 1, 0, 1, 1, 0, 0, 0, 0)),
        ((1, 0, 0, 0, 0, 1, 1, 0, 0), (0, 1, 0, 0, 0, -1, -1, 0, 0)),
        ((1, 0, 0, 0, 0, 0, 0, 1, 1), (0, 1, 0, 0, 0, 0, 0, -1, -1)),
    ))
    opt = optimize(F, brute=True)
    plans = dict(optimum=compile_plan(F, opt["T"], opt["B"]),
                 full_orientation=compile_plan(F, F.active, ()),
                 independent=compile_plan(F, (0, 1), tuple((i,) for i in range(2, F.n))))
    require(all(plan.size == opt[name] for name, plan in plans.items()), "plan costs")
    # The first block has a rank-two code. Two reversals of its pivot interleave
    # with other blocks. The observer gets an event at a time, with no tape lookup.
    prefix = ((2, -1, 3), (6, 1, 2), (0, -1, 1), (5, -1, 4), (4, -1, 2),
              (8, -1, 3), (7, -1, 1), (1, 1, 3), (3, -1, 4), (6, -1, 2),
              (2, -1, 1), (8, 1, 1), (4, 1, 4), (0, 1, 2), (7, 1, 4),
              (5, 1, 2), (3, -1, 0), (1, -1, 2), (2, -1, 2))
    requests = ((0, (1, 3)), (1, (4, 0)), (2, (2, 4)))
    best = plans["optimum"]
    exact = sweep(F, best, (prefix,), requests)
    public, fresh = (1, 3, 2, 4), (0, 3, 1)
    state = cold_start(best, public)
    trace = [state]
    for e in prefix:
        state = push(best, state, e)
        trace.append(state)
    g = reference(F.n, F.p, prefix)
    j, z = requests[0]
    y = decode(best, state, j, z, public, fresh)
    x = pullback(g, y, F.p)
    require(mv(F.requests[j], x, F.p) == z, "illustration")
    demo = dict(prefix=prefix, public=public, fresh=fresh, trace=trace, j=j, z=z,
                current=y, original=x, observed=mv(F.requests[j], x, F.p))

    # Separate deterministic generators for events and test inputs. No events
    # depend on a public or fresh draw. Test every j,z as a separate one-shot run.
    events = Random(6779)
    tape = Random(1253)
    stream = tuple((events.randrange(F.n), events.choice((-1, 1)), events.randrange(F.p))
                   for _ in range(10007))
    g = reference(F.n, F.p, stream)
    public_source = tuple(tape.randrange(F.p) for _ in range(7))
    long_runs = {}
    for name, plan in plans.items():
        public = public_source[:plan.public_len]
        state = cold_start(plan, public)
        for e in stream:
            state = push(plan, state, e)
        invariant(plan, state, public, g)
        count = 0
        for j, A in enumerate(F.requests):
            for z in vectors(F.p, len(A)):
                fresh = tuple(tape.randrange(F.p) for _ in range(plan.fresh_len(j)))
                y = decode(plan, state, j, z, public, fresh)
                require(mv(A, pullback(g, y, F.p), F.p) == z, "long stream")
                count += 1
        long_runs[name] = dict(private_states=plan.size, bits=(plan.size - 1).bit_length(),
                               public_digits=plan.public_len,
                               fresh_digits=plan.fresh_len(0), correct=count)
    return dict(requests=F.requests, optimum=opt, exact_queries=requests,
                exact_sweep=exact, trace_example=demo, events=len(stream),
                event_seed=6779, test_tape_seed=1253, methods=long_runs)


def mixed_arity():
    # Inactive third coordinate. Non-consecutive, non-monotone T and B.
    F = Family(3, (((1, 2, 0, 1, 1, 1),),
                   ((1, 1, 0, 0, 1, 0), (0, 2, 0, 1, 2, 1))))
    plan = compile_plan(F, (5, 0, 3), ((4, 1),))
    stream = ((1, -1, 1), (4, -1, 2), (0, -1, 2), (2, 1, 2),
              (5, 1, 2), (1, 1, 2), (2, -1, 1), (3, -1, 0))
    queries = tuple((j, z) for j, A in enumerate(F.requests) for z in vectors(F.p, len(A)))
    return sweep(F, plan, ((), stream), queries)


def main():
    result = dict(indexing="0-based in JSON and Python. Examples in prose are 1-based.",
                  workflow=workflow(), tiny=tiny_sweeps(), mixed_arity=mixed_arity(),
                  subgroup_oracle=[subgroup_check(p, n, m) for p, n, m in
                                   ((3, 2, 5), (5, 2, 7), (3, 3, 3))])
    result["summary"] = dict(
        subgroup_comparisons=sum(t["comparisons"] for t in result["subgroup_oracle"]),
        all_one_step_extensions=sum(t["all_one_step_extensions"] for t in result["tiny"]),
        exact_decodes=sum(t["decodes"] for t in result["tiny"] + [
            result["workflow"]["exact_sweep"], result["mixed_arity"]]),
        long_stream_decodes=sum(t["correct"] for t in result["workflow"]["methods"].values()),
        discrepancies=0)
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
