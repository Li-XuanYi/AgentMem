"""Outcome-only credit via contacts between unrelated task versions.

A task with no signed reward model yet can still act as an instrument.
The compiler learns an observable continuation quotient and chooses a
predictable time to share a single random decision with its partners.
"""

from dataclasses import dataclass
from math import sqrt
from typing import Callable

from .join import Writer, candidates, masses


@dataclass(frozen=True)
class Port:
    """Candidate stopping rule. 0 means continue, otherwise meet with this sign."""
    writer: Writer
    signs: tuple[tuple[int, ...], ...]

    def select(self, coins):
        """Read only the prefix before contact. Returns the contact time and sign."""
        state = 0
        for t, layer in enumerate(self.writer):
            if sign := self.signs[t][state]:
                return t, sign
            state = layer[state][next(coins)]
        return None


@dataclass(frozen=True)
class Concept:
    """Relative step credits and their writer. Common orientation is unknown."""
    writer: Writer
    gains: tuple[tuple[float, ...], ...]

    def compile(self) -> tuple[Port, float]:
        """Maximize expected instrument strength for one local stopping decision."""
        future = [0.] * len(masses(self.writer))
        stops = []
        for row, gains in reversed(list(zip(self.writer, self.gains, strict=True))):
            choices, values = [], []
            for (i, j), gain in zip(row, gains, strict=True):
                wait = (future[i]+future[j])/2
                take = abs(gain) > 0 and abs(gain) >= wait
                choices.append((1 if gain > 0 else -1) if take else 0)
                values.append(max(wait, abs(gain)))
            stops.append(tuple(choices))
            future = values
        return Port(self.writer, tuple(reversed(stops))), future[0]

    def explain(self, word, orientation: int):
        """Online martingale increments, relative to the fair policy."""
        if orientation not in (-1, 1):
            raise ValueError("signed credit requires an identified orientation")
        state = 0
        for row, gain, bit in zip(self.writer, self.gains, word, strict=True):
            yield orientation * gain[state] * (2*bit-1)
            state = row[state][bit]


def edge(writer: Writer, time: int, state: int) -> Port:
    """Stop at this particular memory state, with no exit record."""
    return Port(writer, tuple(tuple(int(t == time and i == state)
                                    for i in range(len(layer)))
                              for t, layer in enumerate(writer)))


def learn(size: int, covariance: Callable, product: Callable, *,
          gap: float, capacity: int, floor: float = 1e-10) -> Concept:
    """Learn from scalar outcome moments. No labeled example joins the store.

    covariance(program, u, v) estimates a centered continuation inner product.
    product(p, q) estimates the product of two expected signed stopped effects.
    """
    if size < 1 or gap <= 0 or capacity < 1:
        raise ValueError("positive size, gap and capacity required")
    writer: Writer = ()
    for t in range(size):
        c = candidates(writer)
        if t == size-1:
            writer += (tuple((0, 0) for _ in c[-1]),)
            break
        reps, labels, diag = [], [], {}
        for i in range(2*len(c[-1])):
            diag[i] = covariance(c, i, i)
            for label, j in enumerate(reps):
                if diag[i]+diag[j]-2*covariance(c, i, j) < gap/2:
                    labels.append(label)
                    break
            else:
                if len(reps) == capacity:
                    raise OverflowError("memory capacity exhausted")
                labels.append(len(reps))
                reps.append(i)
        writer += (tuple(zip(labels[::2], labels[1::2], strict=True)),)

    cells = [(t, i) for t, row in enumerate(writer) for i in range(len(row))]
    # A random action is not a signed label. Only relative signs are identifiable.
    ports = [edge(writer, t, i) for t, i in cells]
    diag = [product(port, port) for port in ports]
    pivot = max(range(len(ports)), key=diag.__getitem__)
    gains = [[0.] * len(layer) for layer in writer]
    if diag[pivot] > floor:
        scale = sqrt(diag[pivot])
        for k, (t, i) in enumerate(cells):
            gain = scale if k == pivot else product(ports[k], ports[pivot])/scale
            mass = masses(writer[:t])[i]
            gains[t][i] = min(1., max(-1., gain/mass))
    return Concept(writer, tuple(tuple(row) for row in gains))


class Relations:
    """Signed equations for task orientations. Never guess an unresolved sign."""

    def __init__(self):
        self.rows = {}

    def reduce(self, mask: int, sign: int):
        if mask < 0 or sign not in (-1, 1):
            raise ValueError("invalid relation")
        while mask:
            bit = mask.bit_length()-1
            if bit not in self.rows:
                break
            lhs, rhs = self.rows[bit]
            mask ^= lhs
            sign *= rhs
        return mask, sign

    def add(self, mask: int, sign: int):
        mask, sign = self.reduce(mask, sign)
        if mask:
            self.rows[mask.bit_length()-1] = mask, sign
            return True
        if sign < 0:
            raise ValueError("conflicting evidence")
        return False

    def read(self, mask: int):
        missing, sign = self.reduce(mask, 1)
        return None if missing else sign
