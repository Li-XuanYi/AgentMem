"""One data bit per key. The public random table and design arm are separate."""

from dataclasses import dataclass
from math import cos, pi, prod, sqrt
from typing import Callable


@dataclass(frozen=True)
class Point:
    p: float
    mass: float
    weight: float


def design(n: int, cap: float = 0.5) -> tuple[Point, ...]:
    """Derivative interpolation on the positive extrema of an odd Chebyshev."""
    if type(n) is not int or n < 1 or not 0 < cap <= 1:
        raise ValueError("positive integer degree and 0 < cap <= 1 required")
    k = 2*n - 1
    nodes = [cap * cos(i*pi/k)**2 for i in range(n)]
    rows = []
    for x in nodes:
        lagrange = prod(y/(y-x) for y in nodes if x != y)
        mass = abs(lagrange) * sqrt(cap/x) / k
        rows.append(Point(x, mass, lagrange / (mass*x)))
    return tuple(rows)


def moments(rows, distinct: int):
    """First and second moment of credit given unit reward on acceptance."""
    if distinct < 1:
        raise ValueError("the proposal is always included")
    return tuple(sum(r.mass*r.p**distinct*r.weight**order for r in rows)
                 for order in (1, 2))


def tail(rows):
    """Upper bound for any number of extra distinct values, not just n+1."""
    return prod(r.p/(1-r.p) for r in rows)


class Gate:
    """Keys are external. One byte-serialized bit per observed key, no values."""

    def __init__(self, accept: Callable[[str], bool]):
        self.accept = accept
        self.state = {}

    def write(self, key, value):
        self.state[key] = bool(self.state.get(key, True) and self.accept(value))

    def checkpoint(self):
        # Exact serialization with key names. The arm and coin source are external.
        import json
        packed = json.dumps({k: int(v) for k, v in self.state.items()},
                            sort_keys=True, separators=(",", ":")).encode()
        self.state = {k: bool(v) for k, v in json.loads(packed).items()}
        return len(packed)

    def allow(self, key, action):
        return self.state.get(key, True) and self.accept(action)


def evaluate(program, sources, history, query, proposal, accept):
    """Each source is a learned text span program. The union runs on one cell."""
    from experiments.latebind.paths import shape, words

    gate = Gate(accept)
    peak = 0
    for text in history:
        row = words(text)
        for source in sources:
            pair = source.read(row)
            if pair:
                gate.write(*pair)
        peak = max(peak, gate.checkpoint())
    ask = words(query)
    if shape(ask) != program.question:
        raise ValueError("unsupported query shape")
    return gate.allow(ask[program.key], proposal), peak


def compile_tests(old, new):
    """An agreement predicate for the union is the product of the two predicates."""
    return tuple(tuple(sorted(group)) for group in
                 (set(old), set(new), set(old) | set(new)))


def settle(arm, point, observed):
    """Three equally likely arms. None means no outcome on this trial."""
    if arm not in (0, 1, 2):
        raise ValueError("unknown arm")
    if observed is None:
        return (0.0,)*4
    if observed not in (0, 1):
        raise ValueError("expected binary feedback")
    old, new, both = (3*point.weight*int(arm == i) for i in range(3))
    gained, lost = new-both, old-both
    # Newly accepted successes, lost successes, admitted errors, blocked errors.
    return (gained*observed, lost*observed, gained*(1-observed), lost*(1-observed))
