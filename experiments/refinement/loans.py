"""Lease an extra hidden child for a clock interval before settlement.

Exactly one public state may carry hidden children per task per time. There
are two children at reset and settlement. Leases allow a third in between.
"""
from dataclasses import dataclass
from bisect import bisect_left

from .lift import multiply, plan


def compile_lease(chain, last, times):
    if not 1 <= last <= len(chain) or not set(times) <= set(range(1, len(chain))):
        raise ValueError("invalid deadline or loan")
    s = last - 1
    while s in times:
        s -= 1
    # 'last' in the returned Plan is the first transition after this cut.
    return plan(chain, s+1)


def evaluate(config, chain, last, flips, word, assignment):
    """Forward on the two/three child construction. No past trajectory."""
    q = [int(i == 0) for i in range(len(chain[0]))]
    pos, neg = int(assignment == 1), int(assignment == -1)
    for t, (kernel, dst) in enumerate(zip(chain, config.path[1:], strict=True), 1):
        src = config.path[t-1]
        edge = kernel[src][dst]
        new = multiply(q, kernel)
        if flips[t-1] and word[t-1]:
            pos, neg = neg, pos
        if t < config.last:
            off = (new[dst] - q[src]*edge)/2
            pos, neg = pos*edge+off, neg*edge+off
        elif t < last:
            # The third child has mass new[dst]-pos-neg. It stays unmarked.
            pos, neg = pos*edge, neg*edge
        else:
            pos = pos*edge
            neg = new[dst]-pos
        q = new
    a, b = config.score()
    return pos*a+neg*b, pos*a*a+neg*b*b


@dataclass(frozen=True)
class Offer:
    task: int
    start: int
    end: int
    saving: object


def schedule(jobs):
    """One shared lease across independent, offset public clocks.

    Each item is (start time, controller matrices, last possible toggle,
    weight). Generate candidate windows and maximize total weighted savings.
    """
    offers = []
    for j, (start, chain, last, weight) in enumerate(jobs):
        original = plan(chain, last).moment
        for begin in range(1, last):
            better = plan(chain, begin).moment
            offers.append(Offer(j, start+begin, start+last-1, weight*(original-better)))
    offers.sort(key=lambda o: o.end)
    ends = [o.end for o in offers]
    best = [(0, ())]
    for i, offer in enumerate(offers):
        k = bisect_left(ends, offer.start, hi=i)
        value, selected = best[k]
        best.append(max(best[-1], (value+offer.saving, selected+(offer,)), key=lambda p: p[0]))
    return best[-1]


def late_address(d, block):
    """Counts at a late-index cut. A random block gives a variance upper bound.

    The moment ratio is relative to the inverse survival probability of the
    chosen path. Equal-size blocks are assumed.
    """
    if block < 1 or d % block:
        raise ValueError("blocks must partition the coordinates")
    return dict(rank=d, noise_optimal_extras=2**d, block_extras=(d//block)*2**block,
                relative_moment=d//block)
