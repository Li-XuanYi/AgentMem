"""Exhaust short binary schedules using the actual integer states.

Each reachable support has a minimum and a maximum. Unbiasedness forces
both extrema into every successor's convex hull. Conversely one can mix
the two successor endpoints to attain any mean in that hull. Decoding
requires disjoint endpoints, even when the interiors overlap.
"""
import json
from itertools import count, product


def feasible(ends, width):
    keep = [sum(1 << s for s in range(t) if ends[s] >= t)
            for t in range(len(ends))]

    def advance(t, parents):
        if t == len(ends):
            return True
        required = {}
        for word, (lo, hi) in parents.items():
            for bit in (0, 1):
                child = (word & keep[t]) | (bit << t)
                left, right = required.get(child, (lo, hi))
                required[child] = min(left, lo), max(right, hi)

        children = {}
        # At least one child must extend strictly left, and at least one
        # strictly right. Leave space for this at every remaining step.
        spare = len(ends) - t - 1
        todo = sorted(required.items(), key=lambda x: x[1][0] - x[1][1])

        def assign(k, used):
            if k == len(todo):
                return advance(t + 1, children)
            child, (lo, hi) = todo[k]
            for left in range(lo, spare - 1, -1):
                for right in range(hi, width - spare):
                    endpoints = (1 << left) | (1 << right)
                    if used & endpoints:
                        continue
                    children[child] = left, right
                    if assign(k + 1, used | endpoints):
                        return True
            return False

        return assign(0, 0)

    # All intervals contain the start. Each side needs a distinct
    # endpoint per live word, counting the start on both sides.
    peak = max(1 << (mask.bit_count() + 1) for mask in keep)
    return any(advance(0, {0: (i, i)}) for i in range(peak - 1, width - peak + 1))


def check():
    from agentmem.settle import compile_slots

    rows = []
    for h in range(1, 4):
        for ends in product(*(range(t, h) for t in range(h))):
            exact = next(n for n in count(1) if feasible(ends, n))
            predicted = compile_slots(ends).width
            rows.append(dict(ends=ends, exact=exact, predicted=predicted))
    return rows


if __name__ == "__main__":
    results = check()
    print(json.dumps(results, indent=2))
    if any(row["exact"] != row["predicted"] for row in results):
        raise SystemExit(1)
