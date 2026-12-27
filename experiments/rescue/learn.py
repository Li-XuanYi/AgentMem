"""Verify a new memory program on fresh, jointly scored two-read tasks."""

from itertools import combinations, product
from .negative import audit, lift, proofs, sinks
from .synth import compile_samples


def candidates(n, edges):
    return [x for x in product((0, 1), repeat=n)
            if all(x[i] != a or x[j] != b for i, a, j, b in edges)]


def propose(ids, edges, cap=128):
    """A shortest consistent proposal is not a certificate of its own labels."""
    best, cost = None, cap+1
    for x in candidates(len(ids), edges):
        samples = [({p: t for t, bucket in enumerate(sig) for p in bucket}, x[i])
                   for sig, i in ids.items()]
        prog, _ = compile_samples(samples, cost-1)
        if prog is not None:
            best = x, prog
            k, table = prog.tables()
            cost = 3+5*len(table)+8*(k-1)
    return best


def add_result(edges, i, a, j, b, outcome):
    if outcome:
        # Each read is now fixed. Use two repeated-literal clauses.
        edges.extend([(i, 1-a, i, 1-a), (j, 1-b, j, 1-b)])
    else:
        edges.append((i, a, j, b))


def verify(archive, ask, *, depth=6, budget=8, policy="joint", cap=128, planner=propose):
    ids, edges = lift(archive, depth)
    report = []
    allowed = list(combinations(range(len(ids)), 2))
    for _ in range(budget+1):
        clash, fixed, _ = proofs(len(ids), edges)
        if clash or len(ids) > 12 or not ids:
            return None, report
        proposal = planner(ids, edges, cap)
        if proposal is None:
            return None, report
        x, prog = proposal
        if len(fixed) == len(ids):
            return prog, report
        if len(report) == budget:
            break
        groups = sinks(x, edges)
        if policy == "direct":
            if not fixed:
                return None, report
            i, j = next(k for k in range(len(ids)) if k not in fixed), min(fixed)
            a, b, expect = 1-x[i], x[j], 0
        elif policy == "joint":
            if not fixed:
                return None, report
            design = audit(x, edges, min(fixed), allowed, len(groups)//2)
            i, a, j, b, expect = design[0]
        elif policy == "balanced":
            # Strong comparator. No future labels, but enumerate all completions.
            space = candidates(len(ids), edges)
            def imbalance(row):
                i, a, j, b = row
                size = sum(v[i] == a and v[j] == b for v in space)
                return abs(len(space)-2*size)
            i, a, j, b = min(((i, a, j, b) for i, j in allowed
                              for a, b in product((0, 1), repeat=2)), key=imbalance)
            expect = int((x[i], x[j]) == (a, b))
        else:
            raise KeyError(policy)
        outcome = ask(ids, i, a, j, b)
        report.append(dict(forced=len(fixed), free_groups=len(groups),
                           predicted=expect, observed=outcome, refuted=int(expect != outcome)))
        add_result(edges, i, a, j, b, outcome)
    return None, report
