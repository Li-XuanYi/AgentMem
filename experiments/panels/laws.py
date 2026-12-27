"""One-step extremizers and forward propagation. No simulator history is read."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import comb, lcm


def diameter(n, p):
    if n < 3 or not 0 <= p <= F(1, 2):
        raise ValueError("use n >= 3, 0 <= p <= 1/2")
    if n == 4 and p > F(1, 3):
        return 1 - min((3*p*p - p)/2, (1-2*p)**2)
    return min(F(1), ((n-1)*p)**2)


def _three(n, p, support):
    """Match total mass and both factorial moments on three weights."""
    for tri in combinations(support, 3):
        mass = [F(0)] * (n+1)
        for i in tri:
            j, k = (t for t in tri if t != i)
            mass[i] = (n*(n-1)*p*p + n*p*(1-j-k) + j*k) / ((i-j)*(i-k))
        if min(mass) >= 0:
            return tuple(mass)
    raise ValueError("infeasible support")


def laws(n, p):
    """The two rows are distributions of the number of ones, indexed 0..n."""
    p = F(p)
    target = diameter(n, p)
    if p <= F(1, n-1):
        pair = (_three(n, p, (0, 1, n)), _three(n, p, (0, 1, 2)))
    elif n == 4:
        pair = (_three(n, p, (1, 3, 4)), _three(n, p, (0, 2, 4)))
    else:
        evens = tuple(range(0, n, 2))
        other = tuple(t for t in range(n+1) if t not in evens)
        pair = (_three(n, p, other), _three(n, p, evens))
    assert sum(abs(a-b) for a, b in zip(*pair)) / 2 == target
    return pair


def atoms(weights):
    n = len(weights)-1
    return tuple(weights[i.bit_count()]/comb(n, i.bit_count()) for i in range(1 << n))


@dataclass(frozen=True)
class Panel:
    """Allowed old job state is exactly the new integer of n physical flags."""
    cdf: tuple
    readout: tuple
    scale: int

    def write(self, value, rng):
        r = rng.randrange(self.scale)
        for index, end in enumerate(self.cdf[value]):
            if r < end:
                return index
        raise ArithmeticError("invalid probability table")

    def read(self, flags):
        return self.readout[flags]


def panel(n, p, mode):
    """Exact categorical sampler for small panels, one integer per outcome."""
    a, b = laws(n, p)
    positive = tuple(y > x for x, y in zip(a, b))
    if mode == "rare":
        if not 0 < p < F(1, n-1):
            raise ValueError("weight-two mode requires the sparse regime")
        positive = tuple(j == 2 for j in range(n+1))
    elif mode != "decision":
        raise ValueError(mode)
    rows = atoms(a), atoms(b)
    scale = lcm(*(v.denominator for row in rows for v in row))
    cdf = []
    for row in rows:
        end, cuts = 0, []
        for v in row:
            end += int(v * scale)
            cuts.append(end)
        cdf.append(tuple(cuts))
    return Panel(tuple(cdf), tuple(int(positive[x.bit_count()]) for x in range(1 << n)), scale)


def propagation(n, p, h, mode):
    """Conditional laws given the initial cue. Uses weight symmetry."""
    if h < 1:
        raise ValueError(h)
    a, b = laws(n, p)
    keep = {i for i, (x, y) in enumerate(zip(a, b)) if y > x}
    if mode == "rare":
        if not 0 < p < F(1, n-1):
            raise ValueError("outside sparse region")
        keep = {2}
    elif mode != "decision":
        raise ValueError(mode)
    lo, hi = (sum(row[i] for i in keep) for row in (a, b))
    gain = hi-lo
    span = gain ** (h-1)
    start = (1-span)*lo/(1-gain) if gain != 1 else 0
    return tuple(tuple((1-u)*x + u*y for x, y in zip(a, b))
                 for u in (start, start+span))


def quality(rows):
    """Decision TV and posterior second moment for two equiprobable cues."""
    tv = sum(abs(x-y) for x, y in zip(*rows)) / 2
    j = sum((x-y)**2/(x+y) for x, y in zip(*rows) if x+y) / 2
    return tv, j
