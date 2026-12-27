"""Infer per-read tests from failed pairs under an exact-acceptance contract.

No program sees a positive teacher or the evaluator's bank of action values.
Each Record identifies one failed plan. A node represents a read profile
at the current path depth, never a supplied state or a ground truth label.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from struct import pack, unpack_from
from itertools import combinations

from .synth import compile_samples, paths


def profile(root, events, depth):
    """Order the final occurrences of all data-derived selectors, preserving ties."""
    bucket = defaultdict(list)
    for route, time in paths(root, events, depth).items():
        bucket[time].append(route)
    return tuple(tuple(sorted(bucket[t])) for t in sorted(bucket))


def restrict(sig, depth):
    rows = [tuple(p for p in bucket if len(p) <= depth) for bucket in sig]
    return tuple(row for row in rows if row)


@dataclass(frozen=True)
class Record:
    endpoints: tuple
    proposal: tuple


def record(case, plan, depth):
    return Record(tuple(profile(root, case.events, depth) for root in case.roots), plan)


def encode(archive):
    """Actual binary encoding. No handle values or timestamps are retained."""
    ids, profiles, rows = {}, bytearray(), bytearray()
    for rec in archive:
        refs = []
        for sig in rec.endpoints:
            if sig not in ids:
                ids[sig] = len(ids)
                profiles.extend(pack("<H", len(sig)))
                for group in sig:
                    profiles.extend(pack("<H", len(group)))
                    for route in group:
                        profiles.extend(pack("<B", len(route)))
                        for tag, a, b in route:
                            profiles.extend(pack("<BBb", tag, a, b))
            refs.append(ids[sig])
        rows.extend(pack("<HHB", *refs, 2*rec.proposal[0]+rec.proposal[1]))
    return bytes(pack("<HI", len(ids), len(archive))+profiles+rows)


def decode(data):
    """Reconstruct only aggregate profiles and failed plans."""
    pos = 0

    def take(fmt):
        nonlocal pos
        from struct import calcsize
        val = unpack_from(fmt, data, pos)
        pos += calcsize(fmt)
        return val

    n, m = take("<HI")
    sigs = []
    for _ in range(n):
        sig = []
        for _ in range(take("<H")[0]):
            group = []
            for _ in range(take("<H")[0]):
                group.append(tuple(take("<BBb") for _ in range(take("<B")[0])))
            sig.append(tuple(group))
        sigs.append(tuple(sig))
    archive = []
    for _ in range(m):
        i, j, code = take("<HHB")
        if code > 3 or i >= n or j >= n:
            raise ValueError("invalid claim")
        archive.append(Record((sigs[i], sigs[j]), divmod(code, 2)))
    if pos != len(data):
        raise ValueError("unexpected trailing material")
    return archive


def lift(archive, depth):
    ids, edges = {}, []
    for row in archive:
        i, j = [ids.setdefault(restrict(sig, depth), len(ids)) for sig in row.endpoints]
        a, b = row.proposal
        edges.append((i, a, j, b))
    return ids, edges


def implication(n, edges):
    adj = {v: [] for v in range(2*n)}
    for k, (i, a, j, b) in enumerate(edges):
        adj[2*i+a].append((2*j+1-b, k))
        adj[2*j+b].append((2*i+1-a, k))
    return adj


def chain(adj, src, dst):
    todo, prev = deque([src]), {src: None}
    while todo:
        u = todo.popleft()
        if u == dst:
            steps = []
            while prev[u] is not None:
                u, k = prev[u]
                steps.append(k)
            return tuple(reversed(steps))
        for v, k in adj[u]:
            if v not in prev:
                prev[v] = u, k
                todo.append(v)
    return ()


def proofs(n, edges):
    adj = implication(n, edges)
    # A test is a sequence of failed cases witnessing an implication
    # from the rejected read to its complement.
    rejected = {v: path for v in adj if (path := chain(adj, v, v ^ 1))}
    clash = [i for i in range(n) if 2*i in rejected and 2*i+1 in rejected]
    fixed = {v//2: 1-v%2 for v in rejected} if not clash else {}
    return clash, fixed, rejected


def valid_chain(edges, literal, indices):
    node = literal
    for k in indices:
        i, a, j, b = edges[k]
        if node == 2*i+a:
            node = 2*j+1-b
        elif node == 2*j+b:
            node = 2*i+1-a
        else:
            return False
    return node == literal ^ 1


def discover(archive, max_depth=6, cap=128):
    trace = []
    for depth in range(1, max_depth+1):
        ids, edges = lift(archive, depth)
        clash, fixed, rejected = proofs(len(ids), edges)
        if not all(valid_chain(edges, key, seq) for key, seq in rejected.items()):
            raise AssertionError("broken proof")
        trace.append(dict(depth=depth, nodes=len(ids), conflicts=len(clash),
                          forced=len(fixed), longest=max(map(len, rejected.values()), default=0)))
        if clash:
            continue
        # The first consistent representation may still alias histories.
        # Never silently complete a free variable or call a prior a proof.
        if len(fixed) < len(ids):
            return None, trace
        samples = [({p: t for t, bucket in enumerate(sig) for p in bucket}, fixed[i])
                   for sig, i in ids.items()]
        prog, visits = compile_samples(samples, cap)
        trace[-1]["programs"] = visits
        if prog is not None:
            return prog, trace
    return None, trace


def sinks(candidate, edges):
    """Return exactly the inclusion-minimal alternative flip sets."""
    n = len(candidate)
    reach = [{i} for i in range(n)]
    conflicts = []
    for i, a, j, b in edges:
        u, v = candidate[i] != a, candidate[j] != b
        if not u and not v:
            raise ValueError("candidate contradicts a failure")
        if u and v:
            conflicts.append((i, j))
        elif u:
            reach[i].add(j)
        else:
            reach[j].add(i)
    for j in range(n):
        for row in reach:
            if j in row:
                row.update(reach[j])
    return sorted({tuple(sorted(row)) for row in reach
                   if all(reach[j] == row for j in row)
                   and not any(i in row and j in row for i, j in conflicts)})


def audit(candidate, edges, anchor, legal, passes):
    """Candidate-verification design, not identification after a refutation.

    legal lists allowed endpoint pairs for positive checks. The model also
    permits a fresh failure check between the fixed anchor and any endpoint.
    """
    groups = sinks(candidate, edges)
    if passes < 0:
        raise ValueError("non-negative pass budget required")
    if not groups:
        return []
    _, forced, _ = proofs(len(candidate), edges)
    if anchor not in forced or forced[anchor] != candidate[anchor]:
        raise ValueError("need an independently forced anchor")
    home = {i: k for k, g in enumerate(groups) for i in g}
    pairs = {(min(home[i], home[j]), max(home[i], home[j])): (i, j)
             for i, j in legal if i in home and j in home and home[i] != home[j]}
    # Tiny designs. Use a matching library for large graphs.
    for size in range(min(passes, len(groups)//2), -1, -1):
        for selection in combinations(pairs, size):
            used = set(x for edge in selection for x in edge)
            if len(used) < 2*size:
                continue
            out = []
            for edge in selection:
                i, j = pairs[edge]
                out.append((i, candidate[i], j, candidate[j], 1))
            for k, g in enumerate(groups):
                if k not in used:
                    i = g[0]
                    out.append((i, 1-candidate[i], anchor, candidate[anchor], 0))
            return out
    raise AssertionError("empty matching is always valid")
