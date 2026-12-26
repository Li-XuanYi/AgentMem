"""Exact finite enumeration of linear write fibers. Bit vectors are ints."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import floor, log2
from pathlib import Path
import json


def subspaces(n, d):
    """Unique reduced-row-echelon bases for d-flats through zero."""
    for piv in combinations(range(n), d):
        free = [(i, j) for i, p in enumerate(piv) for j in range(p + 1, n)
                if j not in piv]
        for assignment in range(1 << len(free)):
            rows = [1 << p for p in piv]
            for b, (i, j) in enumerate(free):
                rows[i] |= ((assignment >> b) & 1) << j
            yield rows


def span(rows):
    points = [0]
    for a in rows:
        points += [a ^ b for b in points]
    return points


def columns(rows, n):
    return {sum(((a >> j) & 1) << i for i, a in enumerate(rows))
            for j in range(n)}


@lru_cache(None)
def flat_masks(k):
    return [(d, sum(1 << i for i in span(rows))) for d in reversed(range(k))
            for rows in subspaces(k, d)]


@lru_cache(None)
def depth(k, chars):
    mask = sum(1 << a for a in chars)
    return next(d for d, w in flat_masks(k) if not mask & w)


def check(m):
    hist = {}
    for k in range(1, m + 1):
        tally = Counter()
        for basis in subspaces(m, k):
            chars = columns(basis, m)
            if 0 in chars:
                continue
            remaining = depth(k, tuple(sorted(chars)))
            tally[remaining] += 1
            assert (remaining == 0) == (len(chars) == (1 << k) - 1)
            assert ((1 << m) - 1 in span(basis)) == (remaining == k - 1)
            assert k - remaining <= floor(log2(len(chars) + 1))
            # Directly check all feasible one-bit refinements on small cubes.
            if m <= 5:
                points = span(basis)
                for h in range(1, 1 << k):
                    cell = [s for u, s in enumerate(points) if (u & h).bit_count() % 2]
                    fair = all(2 * sum((s >> j) & 1 for s in cell) == len(cell)
                               for j in range(m))
                    assert fair == (h not in chars)
        assert max(tally) == k - 1
        hist[k] = dict(sorted(tally.items()))
    gap = max(k - 1 - min(t) for k, t in hist.items())
    assert gap == floor(log2(m + 1)) - 1
    return dict(n_fibers=sum(sum(t.values()) for t in hist.values()),
                maximal_gap=gap, histogram_by_k_and_depth=hist)


if __name__ == "__main__":
    data = {m: check(m) for m in range(2, 8)}
    print(json.dumps(data))
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf8")
