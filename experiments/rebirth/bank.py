"""Private capacity splitting for a sequence of adaptive program installations.

Exact integer reference implementation for a known maximum number of input events.
No randomness shared with the caller's policy. Storage refers to resident payloads,
not working space of this deliberately simple integer sampler.
"""

from collections import deque
from fractions import Fraction

from .tape import Tape, tail


def concentrated(r, b, t):
    """Worst fixed allocation for surviving a suffix of exactly t events."""
    if not t:
        return [0] * r
    return [max(0, min(t, b - i * t)) for i in range(r)]


def allocation_cdf(d, choices, t):
    ans = Fraction(1)
    for k in choices:
        ans *= 1 - tail(d, t, k)
    return ans


def capacity_cdf(d, r, b, t):
    return allocation_cdf(d, concentrated(r, b, t), t)


class Law:
    """Integer CDF of capacity, capped at horizon h. Domain [0, h]."""

    def __init__(self, h, d, r, b):
        if h < 1 or d < 2 or r < 0 or b < 0:
            raise ValueError("invalid limits")
        self.h, self.d, self.r, self.b = h, d, r, b
        self.unit = d**(h*r)

    def cdf(self, t):
        if t < 0:
            return 0
        if t >= self.h or self.r == 0:
            return self.unit
        return int(capacity_cdf(self.d, self.r, self.b, t) * self.unit)

    def draw(self, rng):
        return quantile(self.h, self.cdf, rng.randrange(self.unit))


def quantile(upper, cdf, u):
    lower = 0
    while lower < upper:
        mid = (lower + upper) // 2
        if u < cdf(mid):
            upper = mid
        else:
            lower = mid + 1
    return lower


def split(parent, m, k, rng):
    """Disintegrate one capacity into independent current and future capacities."""
    if not parent.r or not 0 <= k <= parent.b:
        raise ValueError("credit menu budget exceeded")
    current = Law(parent.h, parent.d, 1, k)
    future = Law(parent.h, parent.d, parent.r - 1, parent.b - k)
    u = rng.randrange(parent.cdf(m-1), parent.cdf(m))

    def joint(t):
        return current.cdf(t) * future.cdf(t)

    assert u < joint(m)
    top = quantile(m, joint, u)
    # Given max = top, either current hits top, or only the future hits top.
    first = (current.cdf(top) - current.cdf(top-1)) * future.cdf(top)
    if rng.randrange(joint(top) - joint(top-1)) < first:
        a = top
        b = quantile(top, future.cdf, rng.randrange(future.cdf(top)))
    else:
        a = quantile(top-1, current.cdf, rng.randrange(current.cdf(top-1)))
        b = top
    return a, b, future


class Bank:
    """Install r newly chosen programs, allocating up to b nominations in total."""

    def __init__(self, horizon, d, r, b, rng):
        self.law = Law(horizon, d, r, b)
        self._rng = rng
        self._raw = deque(maxlen=self.law.draw(self._rng))
        self._steps = 0

    def write(self, x):
        if self._steps >= self.law.h:
            raise ValueError("declared horizon exhausted")
        self._raw.append(x)
        self._steps += 1

    def evaluate(self, k, selector, program, choose):
        """Expose states only. Program methods must be pure and reset on a clock hit."""
        if not self._steps:
            raise ValueError("empty history")
        a, b, after = split(self.law, self._raw.maxlen, k, self._rng)
        tape = Tape.from_reserve(self.law.d, k, self._raw, self._steps, a)
        self._raw = deque(self._raw, maxlen=b)
        self.law = after
        execute = tape.seal(selector, self._rng)
        factual = execute(program)
        target = choose(factual)
        return factual, execute(program, target), target
