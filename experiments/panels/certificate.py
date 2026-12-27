"""Exact TV diameter bounds for four pairwise independent Bernoulli(p) bits.

At a fixed p the total mass, first moments and pair moments fix the eleven
Walsh coefficients of orders 0, 1 and 2. A particular signed solution assigns
the masses below to each atom of a given weight. The remaining five Walsh
characters are an orthogonal basis for all perturbations preserving the moments.
Every vertex has five linearly independent tight nonnegativity constraints.
Thus enumerating all five-atom zero sets covers all vertices, even at a p
where more than five masses vanish. Convexity in each argument extends a TV
bound for vertex pairs to the whole polytope.
"""

import json
from fractions import Fraction
from itertools import combinations


ATOMS = range(16)
WALSH = tuple(
    tuple((-1) ** (x & mask).bit_count() for mask in ATOMS if mask.bit_count() >= 3)
    for x in ATOMS
)
# Coefficients in the power basis 1, p, p^2, indexed by Hamming weight.
BASE = ((1, -4, 6), (0, 1, -3), (0, 0, 1), (0, 0, 0), (0, 0, 0))
INTERVALS = (
    (Fraction(1, 3), Fraction(2, 5), (1, Fraction(1, 2), Fraction(-3, 2))),
    (Fraction(2, 5), Fraction(1, 2), (0, 4, -4)),
)


def _solve(zeros):
    """Solve five zero-mass equations for all three powers of p at once."""
    rows = [WALSH[x] + tuple(-a for a in BASE[x.bit_count()]) for x in zeros]
    for k in range(5):
        pivot = next((i for i in range(k, 5) if rows[i][k]), None)
        if pivot is None:
            return None
        rows[k], rows[pivot] = rows[pivot], rows[k]
        ref = rows[k]
        # Cross multiplication keeps the row operations integral.
        for i, row in enumerate(rows):
            if i != k and row[k]:
                rows[i] = tuple(ref[k] * a - row[k] * b for a, b in zip(row, ref))
    return tuple(tuple(Fraction(v, row[i]) for v in row[5:]) for i, row in enumerate(rows))


def _masses(solution):
    powers = tuple(zip(*solution))
    return tuple(
        tuple(
            a + sum(v if s > 0 else -v for s, v in zip(WALSH[x], coeffs))
            for a, coeffs in zip(BASE[x.bit_count()], powers)
        )
        for x in ATOMS
    )


def _bernstein(poly, u, v):
    """Coefficients for (1-t)^2, 2t(1-t), t^2 where p = (1-t)u + tv."""
    a, b, c = poly
    return (
        a + b * u + c * u * u,
        a + b * (u + v) / 2 + c * u * v,
        a + b * v + c * v * v,
    )


def _max_tv(points):
    if not points:
        raise AssertionError("empty vertex enumeration")
    distances = (
        Fraction(sum(abs(a - b) for a, b in zip(x, y)), 2)
        for x, y in combinations(points, 2)
    )
    return max(distances, default=Fraction(0))


def _check_interval(candidates, u, v, bound):
    limits = _bernstein(bound, u, v)
    vertices = set()
    endpoints = {u: set(), v: set()}
    for candidate in candidates:
        rows = tuple(_bernstein(poly, u, v) for poly in candidate)
        columns = tuple(zip(*rows))
        # Include vertices feasible only at an endpoint, before filtering.
        for p, column in ((u, columns[0]), (v, columns[2])):
            if min(column) >= 0:
                endpoints[p].add(column)
        if all(min(row) >= 0 for row in rows):
            vertices.add(columns)
        elif not any(max(row) <= 0 and min(row) < 0 for row in rows):
            # All three Bernstein weights are strictly positive in the interior.
            raise AssertionError(("unresolved feasibility", u, v, rows))

    # The same three nonnegative Bernstein weights combine the signed mass
    # differences and the bound. The triangle inequality proves the result.
    maxima = tuple(_max_tv([vertex[k] for vertex in vertices]) for k in range(3))
    if any(value > limit for value, limit in zip(maxima, limits)):
        raise AssertionError(("coefficient bound", u, v, maxima, limits))
    boundary = {}
    for p, limit in ((u, limits[0]), (v, limits[2])):
        maximum = _max_tv(endpoints[p])
        if maximum > limit:
            raise AssertionError(("endpoint bound", p, maximum, limit))
        boundary[str(p)] = {"vertices": len(endpoints[p]), "max_tv": str(maximum)}
    n = len(vertices)
    return {
        "interval": [str(u), str(v)],
        "vertices": n,
        "excluded": len(candidates) - n,
        "pairs": n * (n - 1) // 2,
        "max_tv_coefficients": list(map(str, maxima)),
        "bound_coefficients": list(map(str, limits)),
        "endpoints": boundary,
    }


def certify():
    """Return a JSON-compatible summary or raise on any uncertified case."""
    bases = nonsingular = 0
    solutions = set()
    for zeros in combinations(ATOMS, 5):
        bases += 1
        solution = _solve(zeros)
        if solution is not None:
            nonsingular += 1
            solutions.add(solution)
    candidates = [_masses(solution) for solution in solutions]
    return {
        "passed": True,
        "bases": bases,
        "nonsingular_bases": nonsingular,
        "distinct_candidates": len(candidates),
        "intervals": [_check_interval(candidates, *args) for args in INTERVALS],
    }


if __name__ == "__main__":
    print(json.dumps(certify(), indent=2))
