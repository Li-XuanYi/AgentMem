"""Recover the top-k success table from depth-limited one-bit probes.

Indices start at zero. A mark is the sorted tuple of required indices outside
the compulsory core, or None for an all-failure table. The empty tuple is a
successful mark. No support labels or probe counts are used as inputs.
"""

from bisect import bisect_left
from functools import lru_cache
from itertools import combinations
from math import comb
from typing import Callable, NamedTuple, Optional, Tuple


Move = Tuple[int, ...]
Mark = Optional[Tuple[int, ...]]
Probe = Callable[[Move, int], bool]


class Bounds(NamedTuple):
    lower: int
    upper: int
    information: int
    deep: int
    isolated: int


def _check(n, k, b, max_depth):
    if not (0 < b < k < n and k <= max_depth <= n):
        raise ValueError("require 0 < b < k < n and k <= max_depth <= n")


def _depths(p, b):
    """D[r][i] is the search depth with i unknown positions and r free slots."""
    depths = [[0] + [1] * p]
    for _ in range(b):
        previous = depths[-1]
        row = [0]
        total = 0
        for i in range(p):
            total += 1 << previous[i]
            row.append(total.bit_length())
        depths.append(row)
    return depths


def _weights(depths, p, r):
    # Empty, then possible one-based maxima 1 through p.
    return [1] + [1 << depths[r - 1][i] for i in range(p)]


def _upper(m, d, b, depths):
    p = d + b
    deep = comb(m, b)
    # After the first group misses, charge one probe per later group through
    # the first hit. A group with r initial consecutive items occurs no later
    # than group C(m-r,b-r). If m=b there is only the first group.
    rest = deep - 1
    if m > b:
        for r in range(1, b):
            rest = max(rest, comb(m - r, b - r) - 1 + depths[r][d + r])

    # Append a failure outcome to the first maximum search. A very large
    # continuation gets its own root branch to avoid constructing 2**rest.
    if rest >= depths[b][p]:
        upper = rest + 1
        first = None
    else:
        first = _weights(depths, p, b)
        first.append(max(first[-1], 1 << rest))
        upper = (sum(first) - 1).bit_length()
    return upper, first


@lru_cache(maxsize=128)
def _plan(n, k, b, max_depth):
    _check(n, k, b, max_depth)
    q, m, d = n - k + b, n - max_depth + b, max_depth - k
    information = sum(comb(q, j) for j in range(b + 1)).bit_length()
    with_first = sum(comb(q - 1, j) for j in range(b))
    isolated = (2 * comb(q - 1, b) + with_first - 1).bit_length()
    deep = comb(m, b)
    lower = max(information, deep, isolated)
    if b == 1:
        return Bounds(lower, lower, information, deep, isolated), None, None, max_depth
    depths = _depths(d + b, b)
    upper, first = _upper(m, d, b, depths)
    cap = max_depth
    # The depth is a ceiling. A shallower construction may use fewer calls.
    for offset in range(1, d + 1):
        if upper == lower or comb(m + offset, b) >= upper:
            break
        candidate, weights = _upper(m + offset, d - offset, b, depths)
        if candidate < upper:
            upper, first, cap = candidate, weights, max_depth - offset
    return Bounds(lower, upper, information, deep, isolated), depths, first, cap


def bounds(n: int, k: int, b: int, max_depth: int) -> Bounds:
    """Proven lower and constructive upper bounds on worst-case probe count."""
    return _plan(n, k, b, max_depth)[0]


def _locate(weights, test):
    """Find the first true index using ordered, nondecreasing dyadic weights."""
    offsets = [0]
    for weight in weights:
        offsets.append(offsets[-1] + weight)
    lo, hi = 0, len(weights)
    while hi - lo > 1:
        size = offsets[hi] - offsets[lo]
        half = 1 << ((size - 1).bit_length() - 1)
        # From the right, successive powers of two fill exactly half.
        mid = bisect_left(offsets, offsets[hi] - half, lo + 1, hi)
        if test(mid - 1):
            hi = mid
        else:
            lo = mid
    return lo


def _single(n, k, h, probe):
    """Optimal b=1 schedule. Each new block ends with one of the last h items."""
    core = k - 1
    start = core
    for i in range(1, h):
        deep = n - h + i - 1
        # The h-i remaining bits pay for a binary search and a final check.
        stop = min(n - h, start + (1 << (h - i - 1)) - 1)
        if probe((deep,), stop + 1):
            # [start, stop) is the new ordinary interval. Its extra index
            # stop represents 'deep'. On the first hit the empty mark is
            # temporarily grouped with the smallest candidate.
            lo, hi = start, stop
            while lo < hi:
                mid = (lo + hi) // 2
                if probe((), mid + 1):
                    hi = mid
                else:
                    lo = mid + 1
            item = deep if lo == stop else lo
            if i == 1 and lo == core:
                return () if probe((), core) else (item,)
            return (item,) if probe((item,), k) else None
        start = stop
    return (n - 1,) if probe((n - 1,), k) else None


def recover(n: int, k: int, b: int, max_depth: int, probe: Probe) -> Mark:
    """Ask only probe(move, length). A true answer means all evidence is present."""
    result, depths, first, max_depth = _plan(n, k, b, max_depth)
    if b == 1:
        return _single(n, k, result.upper, probe)
    core = k - b
    start = max_depth - b

    def finish(known, p, r, maximum=None):
        # The unknown interval is [core, core+p). All known indices are later.
        while p and r:
            if maximum is None:
                maximum = _locate(
                    _weights(depths, p, r),
                    lambda t: probe(known, core + t + len(known)),
                )
            if maximum == 0:
                return known
            p = maximum - 1
            known = (core + p,) + known
            r -= 1
            maximum = None
        if p and not probe(known, k):
            return None
        return known

    p = max_depth - core
    if first is None:
        if probe((), max_depth):
            return finish((), p, b)
    else:
        maximum = _locate(first, lambda t: probe((), core + t))
        if maximum <= p:
            return finish((), p, b, maximum)

    groups = combinations(range(start, n), b)
    next(groups)  # The first group is the unmodified prefix of length max_depth.
    for group in groups:
        r = 0
        while r < b and group[r] == start + r:
            r += 1
        if r == 0:
            # A hit would force every member of the group. Test top-k directly.
            if probe(group, k):
                return group
        elif probe(group, max_depth):
            return finish(group[r:], start - core + r, r)
    return None


def succeeds(n: int, k: int, b: int, mark: Mark, move: Move) -> bool:
    """Evaluate the top-k response of a legal move from a recovered mark."""
    _check(n, k, b, k)
    moved = set(move)
    if len(move) > b or len(moved) != len(move) or any(i < 0 or i >= n for i in moved):
        raise ValueError("invalid move")
    if mark is None:
        return False
    # The unmoved part takes the earliest k-len(move) remaining indices.
    return all(
        i in moved or i - sum(j < i for j in moved) < k - len(move)
        for i in mark
    )
