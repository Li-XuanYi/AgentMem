"""Compile unequal-length paired trials and learn reusable cyclic writers."""
from dataclasses import dataclass
from typing import Callable, Iterable

from .join import Writer, masses


@dataclass(frozen=True)
class Cohort:
    """A set of histories defined by the writer, never a stored example."""
    writer: Writer
    target: int

    @property
    def mass(self):
        return masses(self.writer)[self.target]


@dataclass(frozen=True)
class Link:
    left: Cohort
    right: Cohort
    # The shorter program starts later. A None row means one job has not started.
    switches: tuple
    cross: float

    def schedule(self):
        """Mode probabilities for the two diagonal trials and a cross trial."""
        costs = (1/self.left.mass, 1/self.right.mass, 2/self.cross)
        return tuple(x/sum(costs) for x in costs)

    @property
    def yield_rate(self):
        return 4 / (1/self.left.mass + 1/self.right.mass + 2/self.cross)


def link(left: Cohort, right: Cohort) -> Link:
    """Maximize a joint arrival event without enforcing any particular history."""
    if len(left.writer) > len(right.writer):
        left, right = right, left
    if min(left.mass, right.mass) <= 0:
        raise ValueError("unreachable cohort")
    lag = len(right.writer) - len(left.writer)
    values = [[float(i == left.target and j == right.target)
               for j in range(len(masses(right.writer)))]
              for i in range(len(masses(left.writer)))]
    rev = []
    for t in reversed(range(len(right.writer))):
        right_step = right.writer[t]
        if t < lag:
            rev.append(None)
            values = [[(values[0][a]+values[0][b])/2 for a, b in right_step]]
            continue
        dots, before = [], []
        for a, b in left.writer[t-lag]:
            row, val = [], []
            for c, d in right_step:
                same = values[a][c]+values[b][d]
                flip = values[a][d]+values[b][c]
                row.append(flip > same)
                val.append(max(same, flip)/2)
            dots.append(tuple(row))
            before.append(val)
        rev.append(tuple(dots))
        values = before
    return Link(left, right, tuple(reversed(rev)), values[0][0])


@dataclass(frozen=True)
class Loop:
    moves: tuple[tuple[int, int], ...]
    effects: tuple[float, ...]

    def run(self, bits: Iterable[int]) -> int:
        state = 0
        for bit in bits:
            state = self.moves[state][bit]
        return 1 if self.effects[state] >= 0 else -1


def discover(distance: Callable[[Link], float], calibrate: Callable[[Cohort], float],
             *, gap: float, capacity: int) -> Loop:
    """Breadth-first discovery. Tests compare sets at different depths.

    The callback must sample a common suffix law separating different residual
    effects. A capacity error is explicit, never a forced unsupported merge.
    """
    if capacity < 1 or gap <= 0:
        raise ValueError("positive gap and capacity required")
    reps = [Cohort((), 0)]
    complete = []
    prefix: Writer = ()
    while len(complete) < len(reps):
        start, end = len(complete), len(reps)
        # Existing transitions are shared. Only unresolved children get fresh
        # provisional labels. Each represents all histories reaching that edge.
        fresh = tuple((end+2*i, end+2*i+1) for i in range(end-start))
        candidates = prefix + (tuple(complete) + fresh,)
        for u, v in fresh:
            row = []
            for child in (u, v):
                query = Cohort(candidates, child)
                for label, old in enumerate(reps):
                    if distance(link(old, query)) < gap/2:
                        row.append(label)
                        break
                else:
                    if len(reps) == capacity:
                        raise OverflowError("unresolved distinctions exceed capacity")
                    row.append(len(reps))
                    reps.append(query)
            complete.append(tuple(row))
        prefix += (tuple(complete),)
    return Loop(tuple(complete), tuple(calibrate(rep) for rep in reps))
