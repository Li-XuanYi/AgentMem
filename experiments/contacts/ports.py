"""Partial matching propagation, and an exact one-damaged-event summary."""
from collections import Counter, defaultdict
from itertools import product

ANCHOR = -1


def match(left, right):
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("arguments must be distinct")
    return tuple((i, j) for i, a in enumerate(left) for j, b in enumerate(right) if a == b)


def permitted(edge, values):
    u, v, pairs = edge
    return (values[u] if u != ANCHOR else 0, values[v] if v != ANCHOR else 0) in pairs


def solve(widths, edges):
    """Return candidate restrictions per component. Never enumerate the Cartesian product."""
    graph = defaultdict(list)
    for u, v, pairs in set(edges):
        a = dict(pairs)
        b = {j: i for i, j in pairs}
        if len(a) != len(pairs) or len(b) != len(pairs):
            raise ValueError("not a partial matching")
        graph[u].append((v, a))
        graph[v].append((u, b))
    remaining = set(range(len(widths))) | {ANCHOR}
    components = []
    while remaining:
        root = min(remaining)
        nodes, stack = {root}, [root]
        while stack:
            for v, _ in graph[stack.pop()]:
                if v not in nodes:
                    nodes.add(v)
                    stack.append(v)
        remaining -= nodes
        choices = []
        for k in range(1 if root == ANCHOR else widths[root]):
            values, queue = {root: k}, [root]
            ok = True
            while queue and ok:
                u = queue.pop()
                for v, link in graph[u]:
                    j = link.get(values[u])
                    if (j is None or j >= (1 if v == ANCHOR else widths[v])
                            or (v in values and j != values[v])):
                        ok = False
                        break
                    if v not in values:
                        values[v] = j
                        queue.append(v)
            if ok:
                choices.append(values)
        components.append(choices)
    return components


def solutions(widths, edges):
    """Expand only for the small-instance diagnostic."""
    return {tuple(values[i] for i in range(len(widths)))
            for choice in product(*solve(widths, edges))
            for values in [{v: x for part in choice for v, x in part.items()}]}


def brute(widths, edges):
    return {v for v in product(*(range(k) for k in widths))
            if all(permitted(edge, v) for edge in set(edges))}


def signature(widths, paths):
    """One nibble per assignment would suffice. Use a whole byte for clarity.

    Low two bits count failures, saturating at three. Bit two records whether
    two failed contacts ever shared one event in the same path.
    """
    programs = list(product(*(range(k) for k in widths)))
    code = bytearray(len(programs))
    cache = {}
    for path in paths:
        prev = set()
        for edge in path:
            if edge not in cache:
                cache[edge] = {k for k, w in enumerate(programs) if not permitted(edge, w)}
            bad = cache[edge]
            for i in bad:
                code[i] = min(3, (code[i] & 3)+1) | (code[i] & 4) | (4 if i in prev else 0)
            prev = bad
    return bytes(code)


def decode(widths, code, tolerance):
    programs = product(*(range(k) for k in widths))
    if tolerance not in ("strict", "edge", "event"):
        raise ValueError(tolerance)
    return {v for v, k in zip(programs, code, strict=True)
            if (k & 3) <= int(tolerance != "strict")
            or (tolerance == "event" and k == 6)}


def deletion_oracle(widths, paths):
    """Enumerate each possible missing event using the edge multiplicities."""
    all_counts = Counter(e for path in paths for e in path)
    alternatives = {()}
    for path in paths:
        for j in range(len(path)+1):
            alternatives.add(tuple(path[max(0, j-1):j+1]))
    valid = set()
    for pair in alternatives:
        valid.update(brute(widths, all_counts-Counter(pair)))
    return valid


def limits():
    """Same edge counts. The first stream admits the all-zero program after one erasure."""
    wrong = (0, 0, ((1, 1),))
    right = (0, 0, ((0, 0),))
    a, b = [[wrong, wrong, right]], [[wrong, right, wrong]]
    width = (2,)
    assert Counter(a[0]) == Counter(b[0])
    for paths in (a, b):
        assert decode(width, signature(width, paths), "event") == deletion_oracle(width, paths)
    assert (0,) in deletion_oracle(width, a) and (0,) not in deletion_oracle(width, b)
    same, twist = ((0, 0), (1, 1), (2, 2)), ((0, 0), (1, 2), (2, 1))
    cycle = [(0, 1, same), (1, 2, same), (2, 0, twist)]
    assert solutions([3]*3, cycle) == {(0, 0, 0)}
    assert all(len(solutions([3]*3, cycle[:i]+cycle[i+1:])) == 3 for i in range(3))
