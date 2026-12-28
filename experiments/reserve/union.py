"""Instance-minimal payload when the menu is known and ranks are immutable."""
from functools import lru_cache
from itertools import combinations, product

from .slots import reference


def possible(before, j, counts, d):
    """Does some deletion of at most d predecessors admit this record?"""
    gap = 0
    # Maximum net excess on [a,j), including a=j.
    total = 0
    for a in range(j-1, -1, -1):
        total += before[a]-counts[a]
        gap = max(gap, total)
    room = 0
    for k in range(j, len(counts)):
        room += counts[k]
        gap += before[k]-counts[k]
        if room > 0 and gap < d:
            return True
    return False


def union(order, types, menu):
    """Minimal union in one priority scan, O(records * layouts * tiers)."""
    before = [0]*len(menu[0][0])
    result = []
    for i in order:
        j = types[i]
        if j < len(before):
            if any(possible(before, j, m, d) for m, d in menu):
                result.append(i)
            before[j] += 1
    return result


def worst(base, requests, tiers):
    """Exact worst-case extra payload with public types and priorities, tiny layouts only."""
    menu = ((base, 0),)+tuple(requests)

    @lru_cache(None)
    def solve(prefix):
        best = 0
        for j, cost in enumerate(tiers):
            if any(possible(prefix, j, m, d) for m, d in menu):
                after = list(prefix)
                after[j] += 1
                reward = 0 if possible(prefix, j, base, 0) else cost
                best = max(best, reward+solve(tuple(after)))
        return best

    return solve((0,)*len(tiers))


def brute(order, types, menu):
    kept = set()
    for m, d in menu:
        for k in range(min(len(order), d)+1):
            for omitted in combinations(order, k):
                kept.update(reference([i for i in order if i not in omitted], types, m))
    return sorted(kept)


def check():
    summaries = bounds = 0
    shapes = list(product(range(2), repeat=2))
    for a, b in product(shapes, repeat=2):
        for d in range(3):
            menu = ((a, 0), (b, d))
            maximum = 0
            # Each tier can appear in the union at most max(suffix slots + d) times.
            length = sum(max(sum(m[j:])+k for m, k in menu) for j in range(2))
            for types in product((0, 1), repeat=length):
                state = []
                for i in reversed(range(length)):
                    state = union(sorted(state+[i]), types, menu)
                    assert state == brute(list(range(i, length)), types, menu)
                    summaries += 1
                old = reference(range(length), types, a)
                extra = sum(1+types[i] for i in state if i not in old)
                maximum = max(maximum, extra)
            assert maximum == worst(a, ((b, d),), (1, 2))
            bounds += 1
    return dict(summaries=summaries, bounds=bounds)


if __name__ == "__main__":
    print(check())
