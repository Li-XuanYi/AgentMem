"""Exhaustive check of the binary write horizon for distinct planar slots.

Run with python experiments/settle/convex.py. All coordinates are integers.
Masks index slots in input order. A decoder is shared by all possible states
at its time, and only the most recent bit needs to be decoded.
"""

import json
from collections import Counter
from itertools import combinations, product


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def peel(points, mask):
    """Andrew's monotone chain removes vertices, retaining edge interiors."""
    order = sorted((i for i in range(len(points)) if mask & (1 << i)),
                   key=points.__getitem__)
    vertices = 0
    for indices in (order, reversed(order)):
        chain = []
        for i in indices:
            while len(chain) >= 2 and cross(
                points[chain[-2]], points[chain[-1]], points[i]
            ) <= 0:
                chain.pop()
            chain.append(i)
        for i in chain:
            vertices |= 1 << i
    return mask & ~vertices


def reachable_means(points):
    """Solve mean feasibility exactly by enumerating all basic supports.

    The probability constraints have three rows (mass, x, y), so a feasible
    system has a solution on at most three affinely independent slots.
    Test segments and triangles using integer comparisons, then propagate
    every witness to all supersets of its support.
    """
    n = len(points)
    means = [0] * (1 << n)
    for i in range(n):
        means[1 << i] = 1 << i
    for i, j in combinations(range(n), 2):
        a, b = points[i], points[j]
        for k, p in enumerate(points):
            if cross(a, b, p) == 0 and min(a, b) <= p <= max(a, b):
                means[(1 << i) | (1 << j)] |= 1 << k
    for i, j, k in combinations(range(n), 3):
        a, b, c = points[i], points[j], points[k]
        if cross(a, b, c) == 0:
            continue
        for t, p in enumerate(points):
            signs = (cross(a, b, p), cross(b, c, p), cross(c, a, p))
            if min(signs) >= 0 or max(signs) <= 0:
                means[(1 << i) | (1 << j) | (1 << k)] |= 1 << t
    for i in range(n):
        bit = 1 << i
        for mask in range(1 << n):
            if mask & bit:
                means[mask] |= means[mask ^ bit]
    return means


def verify(points):
    """Compare every depth, preserving the common decoder constraint."""
    n = len(points)
    if n == 0 or len(set(points)) != n:
        raise ValueError("expected nonempty, distinct slots")
    means = reachable_means(points)
    expected = (1 << n) - 1
    # Each mask is the complete set of starts served by one decoder schedule.
    # Distinct schedules inducing the same set are interchangeable as suffixes.
    schedules = {expected}
    sizes = [n]
    colorings = 0
    while expected:
        predecessors = set()
        for suffix in schedules:
            # Colors outside the feasible suffix cannot affect a transition.
            plus = suffix
            while True:
                predecessors.add(means[plus] & means[suffix ^ plus])
                colorings += 1
                if plus == 0:
                    break
                plus = (plus - 1) & suffix
        expected = peel(points, expected)
        # Verify both simultaneous achievability and the upper bound, even
        # for starts outside the suffix. A union alone would miss the former.
        if expected not in predecessors or any(m & ~expected for m in predecessors):
            raise AssertionError((points, len(sizes), expected, sorted(predecessors)))
        sizes.append(expected.bit_count())
        schedules = predecessors
    return {"sizes_by_depth": sizes, "max_horizon": len(sizes) - 2,
            "colorings_checked": colorings}


def main():
    grid = tuple(product(range(3), repeat=2))
    cases = {
        "collinear": [(i, 2 * i + 1) for i in range(10)],
        "convex_position": [(i, i * i) for i in range(10)],
        "edge_and_interior": grid,
        "nested_triangles": [(s * x, s * y) for s in (4, 2, 1)
                             for x, y in ((-1, -1), (1, -1), (0, 1))] + [(0, 0)],
    }
    examples = {name: verify(points) for name, points in cases.items()}
    horizons = Counter()
    trials = 0
    for n in range(1, len(grid) + 1):
        for points in combinations(grid, n):
            result = verify(points)
            horizons[result["max_horizon"]] += 1
            trials += result["colorings_checked"]
    print(json.dumps({
        "examples": examples,
        "nonempty_3x3_subsets": {"count": sum(horizons.values()),
                                "max_horizon_histogram": dict(horizons),
                                "colorings_checked": trials},
        "mismatches": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
