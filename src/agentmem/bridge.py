"""Compile a local writer to turn two separate pair contacts into signed evidence.

The protected writer (transition table and existing credit outputs) must be
recoverable by projection throughout. No event-dependent side channel survives
a tool decision beyond the compiled state.
"""
from dataclasses import dataclass
from itertools import combinations, product

from .join import masses
from .relay import Concept


@dataclass(frozen=True)
class Bridge:
    time: int
    # At first contact, multiply the incoming fair sign by enter[state].
    enter: tuple[int, ...]
    # Use the resulting local decision as the index of a refined destination.
    write: tuple[tuple[int, int], ...]
    project: tuple[int, ...]
    # At second contact, multiply the other fair sign by exit[refined].
    exit: tuple[int, ...]
    gain: float
    ceiling: float
    split: tuple[int, ...]

    def hop(self, state, incoming, outgoing):
        """Execute contacts. Only r is kept between steps."""
        x = incoming * self.enter[state]
        r = self.write[state][int(x > 0)]
        y = outgoing * self.exit[r]
        return x, y, self.project[r]


def compile_bridge(model: Concept, time: int, spare: int) -> Bridge:
    """Exact adjacent-contact synthesis by joint splitting and sign assignment.

    The number of states at the cut is capped at the minimal local width plus
    spare. Ties favor fewer new states. Exhaustive for small widths.
    """
    if spare < 0 or not 0 <= time < len(model.writer)-1:
        raise ValueError("invalid split budget or contact time")
    steps = model.writer[time]
    p = masses(model.writer[:time])
    effect = model.gains[time+1]
    w = len(effect)
    ceiling = sum(m*(abs(effect[a])+abs(effect[b]))/2
                  for m, (a, b) in zip(p, steps, strict=True))
    best = None
    for n in range(min(spare, w)+1):
        for split in combinations(range(w), n):
            projection = tuple(range(w))+split
            options = [[i for i, s in enumerate(projection) if s == j] for j in range(w)]
            for bits in product((-1, 1), repeat=w-n):
                it = iter(bits)
                signs = tuple(1 if j in split else next(it) for j in range(w))+(-1,)*n
                value = [sign * effect[j] for sign, j in zip(signs, projection)]
                policy, enter = [], []
                total = 0.
                for prob, (a, b) in zip(p, steps, strict=True):
                    delta, i, j = max(((value[j]-value[i], i, j)
                                       for i in options[a] for j in options[b]),
                                      key=lambda t: abs(t[0]))
                    policy.append((i, j))
                    enter.append(1 if delta >= 0 else -1)
                    total += prob * abs(delta)/2
                if best is None or total > best.gain:
                    best = Bridge(time, tuple(enter), tuple(policy), projection,
                                  signs, total, ceiling, split)
    return best


def intervals(model: Concept, start: int, end: int, orientation):
    """A lossless nonadjacent construction.

    Each item specifies exactly which base states need a copy, and the incoming
    polarity set at each state. A copy carries a sign only while future
    nonzero credit is reachable. This is a compile-time certificate.
    """
    if not 0 <= start < end < len(model.writer):
        raise ValueError("invalid contact range")
    if any(o not in (-1, 1) for o in orientation):
        raise ValueError("invalid orientation")
    future = {end: {s for s, d in enumerate(model.gains[end]) if d != 0}}
    for t in reversed(range(start+1, end)):
        future[t] = {s for s, ab in enumerate(model.writer[t])
                     if any(v in future[t+1] for v in ab)}
    first = [set() for _ in model.writer[start+1]]
    for (a, b), sign in zip(model.writer[start], orientation, strict=True):
        first[a].add(-sign)
        first[b].add(sign)
    result = []
    live = first
    for t in range(start+1, end+1):
        mixed = tuple(s for s, signs in enumerate(live) if len(signs)==2 and s in future[t])
        result.append((mixed, tuple(frozenset(row) for row in live)))
        if t != end:
            nxt = [set() for _ in model.writer[t+1]]
            for signs, ab in zip(live, model.writer[t], strict=True):
                for child in ab:
                    nxt[child].update(signs)
            live = nxt
    return tuple(result)
