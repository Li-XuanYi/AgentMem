"""Keep exactly the events observable under pair probes and source withdrawal."""

from collections import defaultdict
from itertools import combinations
from math import comb
from typing import NamedTuple


class Event(NamedTuple):
    serial: int
    channel: str
    mask: int
    sources: tuple


def bound(n, r, b):
    return (n - 1) * comb(r + b, r)


def separates(event, i, j):
    return ((event.mask >> i) ^ (event.mask >> j)) & 1


def read(events, channels, i, j, revoked=()):
    """Latest live distinguisher. Events must be in increasing serial order."""
    bad = frozenset(revoked)
    return next((e for e in reversed(events) if e.channel in channels
                 and separates(e, i, j) and bad.isdisjoint(e.sources)), None)


def frontier(newest_first, budget):
    """Yield representative winners and one valid deletion witness for each.

    Any query that skips the current winner must remove one of its sources.
    Branch only over those sources. Duplicate winners can have different children.
    """
    stack = [(0, frozenset())]
    seen = set()
    while stack:
        start, bad = stack.pop()
        if bad in seen:
            continue
        seen.add(bad)
        for k in range(start, len(newest_first)):
            event = newest_first[k]
            if bad.isdisjoint(event.sources):
                yield event, bad
                if len(bad) < budget:
                    stack.extend((k + 1, bad | {s}) for s in event.sources)
                break


def compact(events, n, budget):
    """Unique smallest subsequence preserving answers including serials."""
    if n < 1 or budget < 0:
        raise ValueError("invalid dimension or withdrawal budget")
    by_channel = defaultdict(list)
    last = -1
    for e in events:
        if e.serial <= last or not 0 <= e.mask < 1 << n:
            raise ValueError("require increasing nonnegative serials and valid masks")
        last = e.serial
        if e.mask not in (0, (1 << n) - 1):
            by_channel[e.channel].append(e)
    keep = set()
    for seq in by_channel.values():
        if len(seq) == 1:
            keep.add(seq[0].serial)
            continue
        for i, j in combinations(range(n), 2):
            choices = [e for e in reversed(seq) if separates(e, i, j)]
            keep.update(e.serial for e, _ in frontier(choices, budget))
    return [e for e in events if e.serial in keep]


def saturate(n, r, b):
    """All winners needed, irrespective of event order."""
    return [Event(k, "c", 1 << i, d) for k, (i, d) in enumerate(
        (i, d) for i in range(n - 1) for d in combinations(range(r + b), r))]
