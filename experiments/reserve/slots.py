"""Exact selection, prefix summaries and sharp per-tier hindsight bounds."""
from bisect import bisect_left
from itertools import accumulate

TIERS = (64, 96, 128, 160, 224, 320, 480)
MIX = (18, 25, 19, 14, 9, 5, 4)


def layout(space, copies=1, tiers=TIERS, mix=MIX):
    available = space - copies*sum(tiers)
    weight = sum(c*t for c, t in zip(mix, tiers, strict=True))
    if available < 0 or copies < 0 or not weight:
        raise ValueError("infeasible reserve or mix")
    counts = [available*c//weight for c in mix]
    slack = available - sum(c*t for c, t in zip(counts, tiers))
    for j in reversed(range(len(tiers))):
        if slack >= tiers[j]:
            counts[j] += 1
            slack -= tiers[j]
    counts[0] += slack//tiers[0]
    return tuple(counts)


def depths(base, other, deletions=0):
    """Sharp worst-case depth by tier for one new layout and <= d deletions."""
    if len(base) != len(other) or min(*base, *other, deletions) < 0:
        raise ValueError("invalid intervention")
    old = list(accumulate(base, initial=0))
    new = list(accumulate(other, initial=0))
    result = []
    for j in range(len(base)):
        best = 0
        for h in range(j+1, len(new)):
            room = new[h]-new[j]
            if not room:
                continue
            for a in range(j+1):
                delta = new[h]-new[a] - (old[h]-old[a])
                best = max(best, deletions+min(room, delta))
        result.append(best)
    return tuple(result)


def cut(order, types, counts, reserve=None, independent=False):
    """Take the smallest free compatible slot. Input order is best first."""
    remaining = list(counts)
    free = [k for k, n in enumerate(counts) for _ in range(n)]
    depth = [0]*len(counts) if reserve is None else list(reserve)
    winners, backups = [], []
    for i in order:
        j = types[i]
        if j >= len(counts):
            continue
        if independent:
            if remaining[j]:
                remaining[j] -= 1
                winners.append(i)
                continue
        else:
            p = bisect_left(free, j)
            if p < len(free):
                free.pop(p)
                winners.append(i)
                continue
        if depth[j]:
            backups.append(i)
            depth[j] -= 1
    return winners, backups


def reference(order, types, counts, omitted=None):
    """Independent full scan via residual capacities of all suffix constraints."""
    n = len(counts)
    slack = [sum(counts[j:]) for j in range(n)]
    winners = []
    blocked = next((j for j in range(n) if not slack[j]), n)
    for i in order:
        j = types[i]
        if j >= blocked or i == omitted:
            continue
        winners.append(i)
        for k in range(j+1):
            slack[k] -= 1
            if not slack[k] and k < blocked:
                blocked = k
        if not blocked:
            break
    return winners


def packed(order, sizes, space, omitted=None):
    result = []
    for i in order:
        if i != omitted and sizes[i] <= space:
            space -= sizes[i]
            result.append(i)
    return result
