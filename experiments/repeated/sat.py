"""Exact layered synthesis for one visible reply per layer. No hidden input at run time."""
from itertools import combinations
from time import perf_counter

from experiments.obligations.core import Oracle, indices
from experiments.obligations.pack import clique, graph


def order_rows(blocks, edges):
    degrees = sorted(range(len(blocks)), key=lambda i: -edges[i].bit_count())
    seed = clique(edges, degrees)
    sequence = seed + [i for i in degrees if i not in seed]
    # Order by history, then by world. Each step may number states from scratch.
    return [w for i in sequence for w in indices(blocks[i])]


def build(rows, blocks, k, ties=(), prefix=()):
    """With ties, each (h,j) requires two original history blocks to share a code.
    prefix optionally specifies frozen action choices per world for leading layers.
    """
    from pysat.formula import IDPool
    h = len(rows[0])
    assert h > 0 and all(len(row) == h for row in rows)
    assert sum(b.bit_count() for b in blocks) == len(rows)
    assert sum(blocks) == (1 << len(rows)) - 1
    labels = sorted(set().union(*rows))
    pool, f = IDPool(), []
    var = pool.id
    edges, _ = graph(Oracle(rows), blocks, "adaptive")
    order = order_rows(blocks, edges)
    owners = {i: j for j, b in enumerate(blocks) for i in indices(b)}
    state, action, move = {}, {}, {}

    def mutex(v, required=False):
        if required:
            f.append(list(v))
        f.extend([-a, -b] for a, b in combinations(v, 2))

    for t in range(h):
        for c in range(k):
            action[t,c] = {a: var(("a", t,c,a)) for a in labels}
            mutex(action[t,c].values(), True)
            if t + 1 < h:
                for r in range(3):
                    move[t,c,r] = [var(("m", t,c,r,d)) for d in range(k)]
                    mutex(move[t,c,r], True)
        past = None
        for pos, i in enumerate(order):
            u = owners[i] if t == 0 else i
            x = [var(("x", t,u,c)) for c in range(k)]
            state[t,i] = x
            mutex(x, True)
            if not pos:
                f.append([x[0]])
            else:
                for c in range(1,k):
                    f.append([-x[c], past[c-1]])
            # past[c] certifies a previous occurrence by induction.
            seen = [var(("s",t,pos,c)) for c in range(k)]
            for c, y in enumerate(seen):
                f.append([-y, x[c]] + ([past[c]] if pos else []))
                f.append([-x[c], y])
                if pos:
                    f.append([-past[c], y])
            past = seen
    for i, j in combinations(range(len(blocks)), 2):
        if edges[i] >> j & 1:
            for a, b in zip(state[0,next(indices(blocks[i]))], state[0,next(indices(blocks[j]))]):
                f.append([-a, -b])
    for i, j in ties:
        for a, b in zip(state[0,next(indices(blocks[i]))], state[0,next(indices(blocks[j]))]):
            f.extend(([-a,b], [a,-b]))
    for i in order:
        row = rows[i]
        # The row permutation is an offline witness only.
        play = [{a: var(("p",t,i,a)) for a in sorted(row)} for t in range(h)]
        for a in row:
            mutex([p[a] for p in play], True)
        for t, p in enumerate(play):
            mutex(p.values(), True)
            if t < len(prefix):
                f.append([p[prefix[t][i]]])
            reply = [var(("r",t,i,b)) for b in range(3)]
            if t + 1 < h:
                mutex(reply, True)
                for a, u in p.items():
                    f.append([-u, reply[row[a]]])
                for b in range(3):
                    f.append([-reply[b]] + [u for a, u in p.items() if row[a] == b])
            for c, x in enumerate(state[t,i]):
                for a, y in action[t,c].items():
                    if a not in row:
                        f.append([-x,-y])
                    else:
                        f.append([-x,-y,p[a]])
                        f.append([-x,-p[a],y])
                if t + 1 < h:
                    for b in range(3):
                        for m, z in zip(move[t,c,b], state[t+1,i]):
                            f.extend(([-x,-reply[b],-m,z], [-x,-reply[b],-z,m]))
    return f, state, action, move


def decode(model, data, blocks, h, k):
    _, state, action, move = data
    chosen = set(model)

    def read(slots):
        return next(j for j, v in enumerate(slots) if v in chosen)

    codes = [read(state[0,next(indices(b))]) for b in blocks]
    layers = []
    for t in range(h):
        layer = []
        for c in range(k):
            a = next(a for a,v in action[t,c].items() if v in chosen)
            succ = [read(move[t,c,r]) if t+1 < h else 0 for r in range(3)]
            layer.append([a] + succ)
        layers.append(layer)
    return dict(codes=codes, layers=layers)


def split_clause(clauses, state, components, k):
    """If each component uses one code, the proposed continuation is impossible."""
    last = max(abs(v) for clause in clauses for v in clause)
    flags = []
    for group in components:
        if len(group) <= 1:
            continue
        last += 1
        flags.append(-last)
        for c in range(k):
            clauses.append([last]+[-state[0,i][c] for i in group])
    clauses.append(flags)


def solve(rows, blocks, k, limit=50000, ties=(), prefix=(), backend="cadical195",
          projected=(), first=None):
    from pysat.solvers import Solver
    start = perf_counter()
    data = build(rows, blocks, k, ties, prefix)
    clauses, state, _, _ = data
    if first is not None:
        for i in range(len(rows)):
            clauses.extend([-v] for v in state[0,i][first:])
    if projected:
        split_clause(clauses, state, projected, k)
    with Solver(name=backend, bootstrap_with=clauses) as sat:
        sat.conf_budget(limit)
        ok = sat.solve_limited()
        result = dict(status={True:"sat", False:"unsat", None:"unknown"}[ok],
                      conflicts=sat.accum_stats()["conflicts"], clauses=len(clauses))
        if ok:
            result["program"] = decode(sat.get_model(), data, blocks, len(rows[0]), k)
    result["seconds"] = round(perf_counter()-start, 4)
    return result
