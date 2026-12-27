"""An exact sampler for one post-hoc experiment, not a reusable random seed."""

from collections import deque
from fractions import Fraction
from itertools import islice


def tail(d, t, k):
    """Probability of needing event t+1 in reverse order, before truncation."""
    if t == 0:
        return Fraction(1)
    return Fraction((d - 1 + min(k, t)) * (d - 1)**(t - 1), d**t)


def lifetime(d, k, rng):
    """Draw once before any writer or diagnostic exists."""
    if d < 2 or k < 0:
        raise ValueError("require d >= 2 and K >= 0")

    def wait():
        t = 1
        while rng.randrange(d):
            t += 1
        return t

    first = wait()
    return first + (wait() if first <= k else 0)


def allocation(d, k, t, retained, menu):
    """Yield stop length, compatible earlier reset locations, integer mass.

    Only examine membership of the retained suffix. Zero means no earlier reset.
    The weight of zero is d-1, every actual earlier reset has weight 1.
    """
    if not 1 <= retained <= t or len(menu) > k or not set(menu) <= set(range(1, retained+1)):
        raise ValueError("bad suffix or menu")
    top = int(tail(d, retained-1, k) * d**retained)
    floor = 0 if retained == t else int(tail(d, retained, k) * d**retained)
    marks = []
    for length in range(1, retained + 1):
        at_stop = length in menu
        below = (d - 1 + len(marks) + int(at_stop)) * (d - 1)**(length - 1)
        below = below * d**(retained - length) if length < t else 0
        mass = top - max(floor, below)
        if mass > 0:
            allow_empty = not at_stop or length == t
            yield length, tuple(marks), allow_empty, mass
        if below <= floor:
            break
        top = min(top, below)
        if at_stop:
            marks.append(length)


def draw(d, k, t, retained, menu, rng):
    """Joint reset pattern until the factual and all requested branches coalesce."""
    options = list(allocation(d, k, t, retained, menu))
    coin = rng.randrange(sum(row[3] for row in options))
    for length, earlier, empty, mass in options:
        if coin < mass:
            prior = rng.randrange(len(earlier) + (d - 1) * int(empty))
            clocks = {earlier[prior]} if prior < len(earlier) else set()
            if length < t or rng.randrange(d) == 0:
                clocks.add(length)
            return length, clocks
        coin -= mass
    raise AssertionError("empty conditional distribution")


class Tape:
    """Private, consumed once. The learner may not see the capacity or the records."""

    def __init__(self, d, k, rng):
        self.d, self.k = d, k
        self._raw = deque(maxlen=lifetime(d, k, rng))
        self._steps = 0

    @classmethod
    def from_reserve(cls, d, k, records, steps, capacity):
        if not 1 <= capacity or min(steps, capacity) > len(records):
            raise ValueError("insufficient payload")
        obj = cls.__new__(cls)
        obj.d, obj.k = d, k
        obj._raw = deque(records, maxlen=capacity)
        obj._steps = steps
        return obj

    def write(self, x):
        self._raw.append(x)
        self._steps += 1

    def seal(self, selector, rng):
        """The selector is a reverse-causal predicate of position and current event.

        Earlier cells are scanned only until K nominations. It must not depend on
        the private sampler, the length retained, or any hidden future records.
        """
        if self._raw is None or self._steps == 0:
            raise ValueError("need nonempty unused tape")
        menu = frozenset(islice((i for i, x in enumerate(reversed(self._raw), 1)
                                 if selector(i, x)), self.k))
        n, clocks = draw(self.d, self.k, self._steps, len(self._raw), menu, rng)
        suffix = tuple(islice(reversed(self._raw), n))
        self._raw = None
        # The simulation boundary is private. Return a runner, not the stop location.
        def execute(program, branch=0):
            if not 0 <= branch <= self.k:
                raise ValueError("unavailable branch")
            # A nomination beyond the simulated suffix cannot change any state.
            drop = dict(enumerate(sorted(menu), 1)).get(branch, 0)
            state = program.start()
            for i in range(n, 0, -1):
                if i != drop:
                    state = program.step(state, suffix[i-1], i in clocks)
            return state
        return execute
