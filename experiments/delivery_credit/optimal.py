"""Exact decision-tree search for small depth gaps. See OPTIMAL.md."""
from functools import lru_cache
from itertools import combinations

from .depth import bounds


def _subsets(q, b):
    return [sum(1 << i for i in subset)
            for size in range(b+1) for subset in combinations(range(q), size)]


def _prefixes(q, b, cap):
    for r in range(cap+1):
        core = max(0, r-b)
        for subset in combinations(range(core, q), r-core):
            yield ((1 << core)-1) + sum(1 << i for i in subset)


def exact(n, k, b, cap):
    """Close only the integer gap. Never collapse all failed worlds before probing."""
    lo, hi, *_ = bounds(n, k, b, cap)
    q = n-k+b
    if lo == hi:
        return dict(value=hi, states=0)
    if q > 9:
        raise ValueError("exhaustive analysis limited to nine positions outside the core")
    labels = _subsets(q, b)
    tests = [(s, sum(1 << i for i, x in enumerate(labels) if x & s == x))
             for s in _prefixes(q, b, cap-k+b)]

    def count(live, intersection, outside):
        # If a live small label exists, its supersets within intersection
        # are also compatible. A dead branch needs no further decisions.
        return live.bit_count() + int(outside or intersection.bit_count() > b)

    @lru_cache(maxsize=None)
    def possible(live, intersection, outside, depth):
        classes = count(live, intersection, outside)
        if not live or classes <= 1:
            return True
        if classes > 1 << depth:
            return False
        choices = set()
        for s, mask in tests:
            yes = live & mask
            if not yes:
                continue
            no = live ^ yes
            new = intersection & s
            if not no and new == intersection and not outside:
                continue
            hardest = max(count(yes, new, False), count(no, intersection, outside))
            if hardest <= 1 << (depth-1):
                choices.add((hardest, yes, new, no))
        for _, yes, new, no in sorted(choices):
            if possible(yes, new, False, depth-1) and possible(no, intersection, outside, depth-1):
                return True
        return False

    best = hi
    for d in range(lo, hi):
        if possible((1 << len(labels))-1, (1 << q)-1, True, d):
            best = d
            break
    return dict(value=best, states=possible.cache_info().currsize)


def grid(limit=9):
    summary = []
    # All cores of equal exterior size, move count and slack have the same game.
    cases = 0
    for q in range(2, limit+1):
        for b in range(1, q):
            for cap in range(b+1, q+2):
                args = (q+1, b+1, b, cap)
                bound = bounds(*args)
                cases += 1
                if bound.lower < bound.upper:
                    summary.append(dict(exterior=q, promotions=b, slack=cap-b-1,
                                        lower=bound.lower, upper=bound.upper, **exact(*args)))
    return dict(limit=limit, cases=cases, gaps=summary)


if __name__ == "__main__":
    from .inputs import ROOT, save
    result = grid()
    save(ROOT/"exact.json", result)
    print(result)
