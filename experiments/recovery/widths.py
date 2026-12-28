"""Layer budgets and exact per-decision capacity bounds for CountRecallEasy."""

from functools import lru_cache
from math import comb
from typing import Sequence


@lru_cache(maxsize=16)
def _gains(n: int) -> tuple[tuple[int, ...], ...]:
    """Marginal correct counts by layer and rank, over all balanced decks."""
    if n < 1:
        raise ValueError("n must be positive")
    rows = []
    for t in range(2 * n - 1):
        # X counts ones BEFORE seeing v. Rank X separately for each v:
        # a code may give different answers for the two observations.
        lo, hi = max(0, t - n), min(t, n)
        suffix = 2 * n - t - 1
        gains = [0] * (hi - lo + 1)
        for v in (0, 1):
            counts = [
                comb(t, x) * comb(suffix, n - x - v)
                for x in range(lo, hi + 1)
                if 0 <= n - x - v <= suffix
            ]
            for rank, count in enumerate(sorted(counts, reverse=True)):
                gains[rank] += count
        rows.append(tuple(gains))
    return tuple(rows)


def ceiling(n: int, widths: Sequence[int]) -> int:
    """Correct decisions over C(2n,n) decks, relaxing cross-layer transitions."""
    rows = _gains(n)
    if len(widths) != len(rows) or min(widths) < 1:
        raise ValueError("need one positive width per decision")
    return sum(sum(row[:w]) for row, w in zip(rows, widths))


def _proportional(sizes: list[int], budget: int) -> list[int]:
    """Proportional quotas with a one-code floor and largest remainders."""
    widths = [1] * len(sizes)
    active = sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True)
    total = sum(sizes)
    while active and budget * sizes[active[-1]] < total:
        total -= sizes[active.pop()]
        budget -= 1
    remainder = {}
    for t in active:
        widths[t], remainder[t] = divmod(budget * sizes[t], total)
    spare = budget - sum(widths[t] for t in active)
    for t in sorted(active, key=lambda t: (-remainder[t], t))[:spare]:
        widths[t] += 1
    return widths


def schedules(n: int, bits: int) -> dict[str, list[int]]:
    """Allocate at most 2**bits codes. Ties favor earlier layers."""
    rows = _gains(n)
    sizes = list(map(len, rows))
    budget = min(1 << bits, sum(sizes))
    if budget < len(rows):
        raise ValueError("budget cannot encode even one state per layer")

    # Decreasing marginal gains ensure that selecting the largest gains
    # respects the prefix constraint within each layer (stable sort).
    mass = [1] * len(rows)
    gains = [(gain, t) for t, row in enumerate(rows) for gain in row[1:]]
    gains.sort(key=lambda item: -item[0])
    for _, t in gains[:budget - len(rows)]:
        mass[t] += 1

    # The support is an interval, so min(w, size) residues are reachable.
    lo, hi = 1, max(sizes)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(mid, size) for size in sizes) <= budget:
            lo = mid
        else:
            hi = mid - 1
    modulo = [min(lo, size) for size in sizes]
    spare = budget - sum(modulo)
    free = [t for t, size in enumerate(sizes) if size > lo]
    flat, center = modulo.copy(), modulo.copy()
    for t in free[:spare]:
        flat[t] += 1
    for t in sorted(free, key=lambda t: abs(t - (n - 1)))[:spare]:
        center[t] += 1
    return {
        "mass": mass,
        "support": _proportional(sizes, budget),
        "flat": flat,
        "center": center,
        "modulo": modulo,
    }
