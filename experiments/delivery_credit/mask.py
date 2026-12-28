"""Recover the deployed success table for at most two sufficient sets.

Probes take (moved, cut, hidden index or None). All indices are zero based.
Only the response bit, never the labels or table, is available here.
"""
from collections.abc import Callable

Probe = Callable[[tuple[int, ...], int, int | None], bool]


def bits(indices):
    return sum(1 << p for p in indices)


def recover(n: int, k: int, b: int, ask: Probe, *, linear=False, retry=True) -> tuple[int, ...]:
    """Return a disjunction of exterior bit masks. () never, (0,) always."""
    if not 0 < b < k < n:
        raise ValueError("need 0 < b < k < n")
    c = k - b
    found = []

    def locate(hidden):
        # At entry, the full pool minus 'hidden' is already known positive.
        moved, high = (), n - c
        while len(moved) < b:
            # Every position in moved follows this interval. The high endpoint
            # is positive and every satisfied term in it requires all of moved.
            lo = 0
            while lo < high:
                mid = high - 1 if linear else (lo + high) // 2
                if ask(moved, c + len(moved) + mid, hidden):
                    high = mid
                else:
                    lo = mid + 1
            if high == 0:
                found.append(bits(moved))
                return moved
            high -= 1
            moved += (c + high,)
        if high == 0 or ask(moved, k, hidden):
            found.append(bits(moved))
        return moved

    if not ask((), n, None):
        return ()
    first = locate(None)
    if retry:
        for x in first:
            if ask((), n, x):
                locate(x)
                break
    return tuple(found)
