"""Independent finite checks for the failure-only teaching and audit costs.

Graphs allow loops and parallel edges. Slow enumerators are intentional, for small certificates only.
"""

from itertools import combinations, combinations_with_replacement, product
from math import inf
import json

from .negative import audit
from .learn import candidates


def components(n, edges, skip=None):
    adj = {v: set() for v in range(n) if v != skip}
    for i, j in edges:
        if skip not in (i, j):
            adj[i].add(j)
            adj[j].add(i)
    result = []
    unseen = set(adj)
    while unseen:
        todo, seen = [next(iter(unseen))], set()
        while todo:
            u = todo.pop()
            if u not in seen:
                seen.add(u)
                todo.extend(adj[u]-seen)
        unseen -= seen
        result.append(seen)
    return result


def joined(n, edges, u, v, skip=None):
    return any(u in group and v in group for group in components(n, edges, skip))


def minimum(n, edges):
    """n + fewest cyclic blocks traversed after removing a closing edge."""
    if len(components(n, edges)) != 1:
        raise ValueError("apply separately to connected components")
    if any(i == j for i, j in edges):
        return n
    best = inf
    for idx, (u, v) in enumerate(edges):
        remaining = list(edges)
        remaining.pop(idx)
        if not joined(n, remaining, u, v):
            continue
        if any(not joined(n, remaining[:k]+remaining[k+1:], u, v) for k in range(len(remaining))):
            continue
        cuts = sum(not joined(n, remaining, u, v, k) for k in range(n) if k not in (u, v))
        best = min(best, n+cuts+1)
    return best


def direct_enumeration(n, edges):
    # By complementing columns take the planted solution to be all zeros.
    # Every failure excludes a subcube not containing the planted assignment.
    wrong = list(product((0, 1), repeat=n))[1:]
    all_wrong = (1 << len(wrong))-1
    masks = {}
    for i, j in edges:
        masks[i, j] = [sum(1 << k for k, x in enumerate(wrong) if (x[i], x[j]) == (a, b))
                       for a, b in ((0, 1), (1, 0), (1, 1))]
    for k in range(1, len(edges)+1):
        for chosen in combinations(edges, k):
            for terms in product(*(masks[edge] for edge in chosen)):
                eliminated = 0
                for t in terms:
                    eliminated |= t
                if eliminated == all_wrong:
                    return k
    return inf


def verify_audit(n=4):
    # Vertex 0 is a fixed anchor. Choose one of the four observation states
    # (including absent) for each other pair, with zero as reference candidate.
    pairs = tuple(combinations(range(1, n), 2))
    plans = ((0, 1), (1, 0), (1, 1))
    count = 0
    for codes in product(range(4), repeat=len(pairs)):
        edges = [(0, 1, 0, 1)]+[(i, plans[c-1][0], j, plans[c-1][1])
                              for (i, j), c in zip(pairs, codes) if c]
        alts = candidates(n, edges)[1:]
        for selection in product((False, True), repeat=len(pairs)):
            legal = [p for p, allowed in zip(pairs, selection) if allowed]
            pool = [(i, 0, j, 0, 1) for i, j in legal]
            pool += [(i, 1, 0, 0, 0) for i in range(1, n)]
            for limit in (0, 1):
                plan = audit((0,)*n, edges, 0, legal, limit)

                def sufficient(rows):
                    return (sum(t[-1] for t in rows) <= limit
                            and all(any(((x[i], x[j]) == (a, b)) != y
                                        for i, a, j, b, y in rows) for x in alts))

                assert sufficient(plan)
                assert not any(sufficient(p) for k in range(len(plan)) for p in combinations(pool, k))
                count += 1
    return count


def run():
    cases = 0
    for n in range(2, 6):
        pool = list(combinations(range(n), 2))
        for size in range(n-1, min(len(pool), 7)+1):
            for edges in combinations(pool, size):
                if len(components(n, edges)) == 1:
                    assert minimum(n, edges) == direct_enumeration(n, edges)
                    cases += 1
    repeated = 0
    for n in range(1, 4):
        pairs = list(combinations_with_replacement(range(n), 2))
        for size in range(max(1, n-1), 6):
            for edges in combinations_with_replacement(pairs, size):
                if len(components(n, edges)) == 1:
                    assert minimum(n, edges) == direct_enumeration(n, edges)
                    repeated += 1
    # Every closing choice other than the spine edge touches a degree-two vertex.
    examples = []
    for k in (2, 3, 4):
        # Chain of squares, opposite vertices form the articulation spine.
        edges = [(0, k)]
        for j in range(k):
            for a in (k+1+2*j, k+2+2*j):
                edges += [(j, a), (j+1, a)]
        n = 3*k+1
        assert minimum(n, edges) == n+k
        examples.append(dict(n=n, blocks=k, failures=n+k))
    return {"cohort_graphs": cases, "multigraph_inputs": repeated,
            "audit_cost_cases": verify_audit(), "chains": examples}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
