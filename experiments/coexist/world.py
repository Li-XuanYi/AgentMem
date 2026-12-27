"""Construct adverse task families. The compiler sees only the exported interface."""

from itertools import combinations

from .compiler import Contract


ANCHORS = {0: 0, 4: 1, 8: 2, 9: 3}
REST = (1, 2, 3, 5, 6, 7)


def block_edges():
    # Stable pairs on a six-cycle; these underlying pairs never go to the learner.
    v = [p for p in combinations(range(6), 2) if p[1] - p[0] not in (1, 5)]
    return [(a, b) for a, b in combinations(range(9), 2)
            if (a, b) != (0, 3) and set(v[a]).isdisjoint(v[b])] + [(i, 9) for i in range(9)]


def family(n, forbidden=()):
    """Each forbidden group is a minimal collection that must not fit jointly."""
    edges = set()
    nodes = 4

    def connect(a, b):
        assert a != b
        edges.add(tuple(sorted((a, b))))

    def make():
        nonlocal nodes
        ids = {**ANCHORS, **dict(zip(REST, range(nodes, nodes + 6)))}
        nodes += 6
        for i, j in block_edges():
            connect(ids[i], ids[j])
        return ids

    heads = [make() for _ in range(n)]
    for group in forbidden:
        if not group or len(set(group)) != len(group):
            raise ValueError("need a nonempty subset")
        if len(group) == 1:
            connect(heads[group[0]][1], 2)
            continue
        # Each incidence gets its own phase. Equality of visibility does not
        # copy the phase used by the signed cycle.
        ports = []
        for i in group:
            p = make()
            connect(heads[i][3], p[5])
            connect(p[3], heads[i][5])
            ports.append(p)
        for p, q in zip(ports, ports[1:]):
            connect(p[2], q[7])
        connect(ports[-1][6], ports[0][7])
    return Contract(nodes, tuple(sorted(edges)), tuple((p[0], p[3]) for p in heads))


def tiny(n=3):
    """One forbidden face, without any auxiliary equality copies."""
    if n < 2:
        raise ValueError("at least two probes")
    g = family(n)

    def addr(i, j):
        return 4 + 6*i + REST.index(j)

    extra = [(addr(i, 2), addr(i+1, 7)) for i in range(n-1)]
    extra.append((addr(0, 7), addr(n-1, 6)))
    return Contract(g.n, tuple(sorted(g.old + tuple(extra))), g.probes)
