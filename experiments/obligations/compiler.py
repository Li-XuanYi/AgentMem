"""Counterexample-guided k-coloring. Only the offline compiler needs PySAT."""
from .core import indices, obstruction
from .pack import clique, graph, greedy


def trial(oracle, blocks, kind, k, edges, seed, order, limit=1500):
    from pysat.solvers import Minisat22
    n = len(blocks)
    shared = kind in ("next", "adaptive")
    order = seed + [i for i in order if i not in seed]
    # Reduce permutation symmetry by fixing one conflicting clique and ordering
    # the first use of any remaining messages.
    def var(i, j):
        return i * k + j + 1

    def first(a, j):
        return n * k + a * k + j + 1

    cuts = []
    with Minisat22() as sat:
        add = sat.add_clause
        for j, i in enumerate(seed):
            add([var(i, j)])
        for pos, i in enumerate(order):
            add([var(i, j) for j in range(k)])
            for j in range(k):
                if j > len(seed):
                    add([-var(i, j)] + [var(t, j-1) for t in order[:pos]])
                for t in indices(edges[i] >> (i+1)):
                    add([-var(i, j), -var(i+1+t, j)])
        if shared:
            # Every nonempty class needs a common first action.
            for j in range(k):
                add([first(a, j) for a in range(len(oracle.keys))])
                for a, action in enumerate(oracle.keys):
                    for i, block in enumerate(blocks):
                        if block & ~oracle.domains[action]:
                            add([-first(a, j), -var(i, j)])
        for _ in range(limit):
            left = 100000 - sat.accum_stats()["conflicts"]
            if left <= 0:
                break
            sat.conf_budget(left)
            ok = sat.solve_limited()
            if ok is None:
                break
            if not ok:
                return "unsat", None, cuts
            # Domains are downward closed. Multiple memberships are harmless.
            chosen = set(sat.get_model())
            bins = [[] for _ in range(k)]
            for i in range(n):
                bins[next(j for j in range(k) if var(i, j) in chosen)].append(i)
            groups = [sum(blocks[i] for i in members) for members in bins if members]
            if kind != "adaptive" or all(not oracle.failure(g) for g in groups):
                return "sat", groups, cuts
            for members in bins:
                rest = members
                # Project disjoint obstructions onto histories, one cut for all colors.
                while rest:
                    bad = obstruction(oracle, [blocks[i] for i in rest])
                    if not bad:
                        break
                    core = [rest[t] for t in bad]
                    cuts.append(core)
                    for j in range(k):
                        add([-var(i, j) for i in core])
                    rest = [i for i in rest if i not in core]
    return "unknown", None, cuts


def solve(oracle, blocks, kind):
    relation = "adaptive" if kind == "pairs" else kind
    edges, order = graph(oracle, blocks, relation)
    seed = clique(edges, order)
    best = greedy(oracle, blocks, relation, order)
    if best is None:
        return None, None, {"impossible": True}
    initial = best
    lb = len(seed)
    checks, sizes = [], {}
    while lb < len(best):
        k = (len(best) + lb) // 2
        result, groups, cuts = trial(oracle, blocks, kind, k, edges, seed, order)
        for edge in cuts:
            sizes[len(edge)] = sizes.get(len(edge), 0) + 1
        checks.append([k, result, len(cuts)])
        if result == "unknown":
            break
        if result == "unsat":
            lb = k + 1
        else:
            assert len(groups) <= k and sum(groups) == sum(blocks)
            if kind != "pairs":
                assert all(oracle.possible(g, kind) for g in groups)
            best = groups
    return best, initial, dict(low=lb, high=len(best), greedy=len(initial),
                               clique=seed, calls=checks, cuts=sizes)
