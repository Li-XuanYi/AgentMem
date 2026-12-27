"""Build joint tests from the current partial multiplication table.

A box is a product of allowed symbol sets, one per position. Each observer
needs one bit (still inside the box). No past symbols are supplied to a test.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product as cartesian


def literal(word):
    return tuple((e,) for e in word)


def widths(box):
    return tuple(len(slot) for slot in box)


def covers(a, b):
    # Safe only for equal lengths: align the same slots in both schedules.
    return len(a) == len(b) and all(x >= y for x, y in zip(a, b))


def insert(frontier, box):
    w = widths(box)
    if any(covers(u, w) for u in frontier):
        return
    for u in list(frontier):
        if covers(w, u):
            del frontier[u]
    frontier[w] = box


def boxes(rows, target, limit):
    """Maximal width profiles of products ending at target via certified edges.

    Backward propagation: the preceding effect must admit every chosen event.
    A missing transition is unusable, even if its answer seems predictable.
    """
    k = len(rows[0])

    @lru_cache(None)
    def before(goals, depth):
        if depth == 0:
            return ((),) if 0 in goals else ()
        by_letter = tuple(frozenset(i for i, row in enumerate(rows) if row[j] in goals)
                          for j in range(k))
        intersections = set()
        for s in by_letter:
            if s:
                intersections.update({s & old for old in intersections if s & old})
                intersections.add(s)
        out = {}
        for s in sorted(intersections, key=lambda x: tuple(sorted(x))):
            column = tuple(j for j, domain in enumerate(by_letter) if s <= domain)
            for prefix in before(s, depth-1):
                insert(out, prefix+(column,))
        return tuple(out.values())

    return tuple(box for d in range(limit+1) for box in before(frozenset([target]), d))


@lru_cache(maxsize=4096)
def align(k, left, right):
    """Largest probability of both flags surviving a fixed monotone schedule."""
    if not left and not right:
        return Fraction(1), ()
    options = []
    for x, y in ((1, 1), (1, 0), (0, 1)):
        if len(left) < x or len(right) < y:
            continue
        p, rest = align(k, left[x:], right[y:])
        m = min(left[0] if x else k, right[0] if y else k)
        options.append((p*Fraction(m, k), ((x, y),)+rest))
    return max(options)


@dataclass(frozen=True)
class Plan:
    left: tuple
    right: tuple
    schedule: tuple
    probability: Fraction

    def windows(self, k, rng, accepted=False):
        """Two independent-in-time marginally uniform tapes, no adaptive clock.

        At a joint position, feed a common rank through two fixed permutations.
        Conditioning on the two flags is used only for simulation speed.
        """
        both = [[], []]
        flags = [True, True]
        for tick in self.schedule:
            slots = [box[len(both[j])] if tick[j] else tuple(range(k))
                     for j, box in enumerate((self.left, self.right))]
            rank = rng.randrange(min(map(len, slots)) if accepted else k)
            for j, slot in enumerate(slots):
                if tick[j]:
                    flags[j] &= rank < len(slot)
                    perm = slot + tuple(i for i in range(k) if i not in slot)
                    both[j].append(perm[rank])
        return tuple(tuple(x) for x in both), tuple(flags)


def choose(k, lefts, rights):
    best = None
    for a, b in cartesian(lefts, rights):
        p, path = align(k, widths(a), widths(b))
        key = (p, -len(a)-len(b), -len(path))
        if best is None or key > best[0]:
            best = key, Plan(a, b, path, p)
    return best[1]
