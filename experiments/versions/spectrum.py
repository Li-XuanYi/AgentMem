"""Post-hoc coefficient selection with the same gate and fixed node totals."""

from math import cos, fsum, pi, sqrt
from .probe import Point


def grid(n, cap=0.5):
    if type(n) is not int or n < 1 or not 0 < cap <= 1:
        raise ValueError("invalid grid size or cap")
    # Smallest first. The endpoint at cap has half the barycentric weight.
    return tuple(cap*cos(i*pi/(2*n-1))**2 for i in reversed(range(n)))


def normalize(row):
    total = fsum(row)
    return tuple(x/total for x in row)


def coefficients(nodes):
    """Rows j-1 recover the reward mass on exactly j distinct values."""
    n = len(nodes)
    columns = []
    for i, p in enumerate(nodes):
        poly = [1.]
        for t, q in enumerate(nodes):
            if t == i:
                continue
            # Multiply by (z-q)/(p-q); coefficients do not cancel.
            poly = [(a-q*b)/(p-q) for a, b in zip([0.]+poly, poly+[0.])]
        columns.append(tuple(x/p for x in poly))
    return tuple(zip(*columns))


def optimal(nodes, row):
    return normalize([abs(a)*sqrt(p) for a, p in zip(row, nodes)])


def universal(nodes):
    return normalize([1/(i+1) for i in range(len(nodes))])


def regret(best, mixture):
    """Worst conditional second moment divided by the known-coordinate optimum."""
    return fsum(x*x/y for x, y in zip(best, mixture))


def compile_grid(n, cap=0.5, *, known=None):
    xs = grid(n, cap)
    table = coefficients(xs)
    if known is not None and not 1 <= known <= n:
        raise ValueError("unknown count")
    mix = universal(xs) if known is None else optimal(xs, table[known-1])
    return tuple(tuple(Point(x, m, a/m) for x, m, a in zip(xs, mix, row))
                 for row in table)


def benchmark(n):
    xs = grid(n)
    best = [optimal(xs, row) for row in coefficients(xs)]
    methods = dict(harmonic=universal(xs), uniform=(1/n,)*n, agreement=best[0])
    return {key: round(max(regret(r, mix) for r in best), 6)
            for key, mix in methods.items()}
