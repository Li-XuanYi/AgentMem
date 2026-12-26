"""Store live signed concepts by randomizing settlement of a protected claim.

One state per stream. Values of the protected claim are distinct. A schedule
lists the inclusive last use of each new binary concept (zero-based).
"""
from dataclasses import dataclass
from itertools import permutations, product


def advance(old, live):
    """Pareto-minimal assignments on this layer by earliest feasible position."""
    front = set()
    for previous in old:
        low = {dst: max(previous[p] for p in parents) for dst, parents in live.items()}
        for order in permutations(live):
            current = {}
            last = -1
            for dst in order:
                last = max(last+1, low[dst])
                current[dst] = last
            front.add(tuple(current[d] for d in live))
    survivors = []
    for row in sorted(front, key=sum):
        if not any(all(x <= y for x, y in zip(p, row)) for p in survivors):
            survivors.append(row)
    return [dict(zip(live, row)) for row in survivors]


@dataclass(frozen=True)
class Slots:
    width: int
    pending: tuple
    depth: tuple
    starts: int = 1

    @property
    def center(self):
        return (self.width-self.starts)//2

    def read(self, time, index):
        """Reconstruct only still-live concepts. No version pointer is needed."""
        r = max(self.center-index, index-(self.center+self.starts-1), 0)
        for key, distance in self.depth[time].items():
            if r == distance:
                return dict(zip(self.pending[time], key))
        raise ValueError("unreachable state")

    def pair(self, time, index, label):
        if label not in (-1, 1):
            raise ValueError("input must be a sign")
        if time:
            before = self.read(time-1, index)
        elif self.center <= index < self.center+self.starts:
            before = {}
        else:
            raise ValueError("wrong initial state")
        key = tuple(before[j] for j in self.pending[time][:-1])+(label,)
        d = self.depth[time][key]
        if d == 0:
            return index, index
        return self.center-d, self.center+self.starts-1+d

    def write(self, time, index, label, coin, values=None):
        """Round the old liability to two new endpoints with the same mean.

        values is an optional strictly increasing table of protected promises.
        """
        a, b = self.pair(time, index, label)
        if a == b:
            return a
        if values is None:
            p = (index-a)/(b-a)
        else:
            p = (values[index]-values[a])/(values[b]-values[a])
        return b if coin < p else a


def compile_slots(ends, *, exact=True, starts=1):
    """Minimum states with a free choice of starting site for small overlaps.

    Earliest placements are Pareto pruned. Cost is factorial in the number
    of concurrent label configurations. With exact=False use a feasible
    greedy order for wider schedules.
    """
    n = len(ends)
    if not isinstance(starts, int) or starts < 1:
        raise ValueError("positive number of starting promises required")
    if n and all(x == n-1 and isinstance(x, int) for x in ends):
        rows = tuple({w: i for i, w in enumerate(product((-1, 1), repeat=t+1))}
                     for t in range(n))
        return Slots(starts+2*((1 << n)-1),
                     tuple(tuple(range(t+1)) for t in range(n)), rows, starts)
    if any(not isinstance(x, int) or not t <= x < n for t, x in enumerate(ends)):
        raise ValueError("invalid expiry")
    pending, layers, edges = [], [[{(): 0}]], []
    for t in range(n):
        now = tuple(j for j in range(t+1) if ends[j] >= t)
        prev = pending[-1] if pending else ()
        pending.append(now)
        parents = {key: [] for key in product((-1, 1), repeat=len(now))}
        for p in layers[-1][0]:
            retained = tuple(p[prev.index(j)] for j in now[:-1])
            for mark in (-1, 1):
                parents[retained+(mark,)].append(p)
        edges.append(parents)
        if exact:
            if len(now) > 2:
                raise ValueError("exact mode supports at most two simultaneous labels")
            layer = advance(layers[-1], parents)
        else:
            low = {k: max(layers[-1][0][p] for p in ps) for k, ps in parents.items()}
            row, last = {}, -1
            for k in sorted(low, key=low.get):
                last = max(last+1, low[k])
                row[k] = last
            layer = [row]
        layers.append(layer)
    final = min(layers[-1], key=lambda row: max(row.values()))
    width = 2*max(final.values())+starts
    path = []
    for t in reversed(range(n)):
        path.append(final)
        final = next(row for row in layers[t]
                     if all(row[p] <= final[k] for k, ps in edges[t].items() for p in ps))
    return Slots(width, tuple(pending), tuple(reversed(path)), starts)


def distance(count, window):
    blocks, leftover = divmod(count, window)
    return blocks*((1 << window)-1) + (1 << leftover)-1


@dataclass(frozen=True)
class Rolling:
    """Closed-form online controller. Time counts completed births."""
    horizon: int
    window: int
    starts: int

    def __post_init__(self):
        if self.starts < 1 or not 1 <= self.window <= self.horizon:
            raise ValueError("invalid rolling schedule")

    @property
    def margin(self):
        return distance(self.horizon, self.window)

    @property
    def width(self):
        return self.starts+2*self.margin

    def read(self, count, index):
        if not 0 <= count <= self.horizon:
            raise ValueError("time outside schedule")
        w = self.window
        d = max(self.margin-index, index-(self.margin+self.starts-1), 0)
        mask = d - distance(max(count-w, 0), w)
        if not 0 <= mask < (1 << min(count, w)):
            raise ValueError("unreachable memory")
        return tuple(1 if mask & (1 << (j % w)) else -1
                     for j in range(max(0, count-w), count))

    def pair(self, count, index, sign):
        if sign not in (-1, 1) or not 0 <= count < self.horizon:
            raise ValueError("invalid birth")
        w = self.window
        previous = self.read(count, index)
        d = max(self.margin-index, index-(self.margin+self.starts-1), 0)
        d += (1 << (count % w)) * (int(sign == 1) + int(count >= w and previous[0] == -1))
        if d == 0:
            return index, index
        return self.margin-d, self.margin+self.starts-1+d

    def write(self, count, index, sign, randrange):
        """Exact mean for evenly spaced scores using an integer draw."""
        lo, hi = self.pair(count, index, sign)
        if lo == hi:
            return lo
        return hi if randrange(hi-lo) < index-lo else lo
