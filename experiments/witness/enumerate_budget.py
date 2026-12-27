"""Exhaustive n=3 refinement check. Run python -m experiments.witness.enumerate_budget."""

from fractions import Fraction as F
from itertools import chain
import json

from .frontier import paths


def partitions(size, extra, labels=(0,)):
    """Label blocks in order of first use, giving each partition one name."""
    if len(labels) == size:
        yield labels
        return
    for label in range(min(extra, max(labels) + 1) + 1):
        yield from partitions(size, extra, labels + (label,))


def refinements(routes, budget):
    """Split reachable incoming transitions at each internal vertex in layer order."""
    source, sink = routes[0][0].u, routes[0][-1].v
    incoming = {}
    for layer in zip(*routes):
        for edge in layer:
            if edge.v != sink:
                incoming.setdefault(edge.v, {})[edge] = None
    vertices = list(incoming)

    def visit(i, left, widths, updates):
        if i == len(vertices):
            yield budget - left, updates
            return
        v = vertices[i]
        # Every copy of the tail can take every original outgoing edge.
        keys = [(s, e) for e in incoming[v] for s in range(widths[e.u])]
        for labels in partitions(len(keys), left):
            extra = max(labels)
            yield from visit(i + 1, left - extra, widths | {v: extra + 1},
                             updates | dict(zip(keys, labels)))

    yield from visit(0, budget, {source: 1}, {})


def incidence(routes, updates):
    """One column per (source copy, original edge), one row per complete path."""
    rows = []
    for path in routes:
        state, row = 0, []
        for edge in path:
            row.append((state, edge))
            if edge.v != path[-1].v:
                state = updates[state, edge]
        rows.append(row)
    columns = tuple(dict.fromkeys(chain.from_iterable(rows)))
    return [[int(key in row) for key in columns] for row in rows]


def optimum(matrix, signs):
    """Exact simplex for max signs' A w subject to 0 <= A w <= 1, w free."""
    # Substitute w = x - y with x,y >= 0. The origin is feasible, so the
    # slack variables give a starting basis even for the zero lower bounds.
    m = len(matrix)
    upper = [row + [-v for v in row] for row in matrix]
    lower = [[-v for v in row] for row in upper]
    cost = [sum(s * v for s, v in zip(signs, col)) for col in zip(*upper)]
    basis = list(range(len(cost), len(cost) + 2*m))
    table = []
    for i, row in enumerate(upper + lower):
        slack = [int(j == i) for j in range(2*m)]
        table.append(list(map(F, row + slack + [int(i < m)])))
    table.append(list(map(F, [-v for v in cost] + [0]*(2*m + 1))))

    while True:
        # Bland's rule for both entering and leaving prevents degenerate cycles.
        col = next((j for j, v in enumerate(table[-1][:-1]) if v < 0), None)
        if col is None:
            return table[-1][-1]
        _, _, pivot = min((row[-1]/row[col], basis[i], i)
                          for i, row in enumerate(table[:-1]) if row[col] > 0)
        basis[pivot] = col
        divisor = table[pivot][col]
        table[pivot] = [v/divisor for v in table[pivot]]
        for i, row in enumerate(table):
            if i != pivot and row[col]:
                table[i] = [v - row[col]*p for v, p in zip(row, table[pivot])]


def run():
    n = 3
    words, routes = zip(*paths(n))
    signs = [sum(w) if sum(map(abs, w)) == 1 else 0 for w in words]
    counts, best = [0]*n, [F(0)]*n
    for k, updates in refinements(routes, n-1):
        score = optimum(incidence(routes, updates), signs)
        counts[k] += 1
        best[k] = max(best[k], score)

    per_cue = (1 - F(1, n*n))*F(9, 20)/n
    results = []
    for k in range(n):
        gain = max(best[:k+1])*per_cue
        assert counts[k] and gain == min(n, k+1)*per_cue
        results.append(dict(k=k, refinements_exactly_k=counts[k],
                            best_contrast_exactly_k=float(best[k]),
                            best_gain_at_most_k=float(gain)))
    return dict(cues=n, all_paths=len(routes), budgets=results)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
