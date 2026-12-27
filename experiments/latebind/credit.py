"""Streaming credit for a growing list of rival bindings.

Tags have independent integer lanes so that widening a lane never requires
the old trials. Integers represent bit strings, not counters.
"""

from dataclasses import dataclass
from math import comb


def levels(n):
    if n < 1:
        raise ValueError("empty registry")
    return (n.bit_length()+1)//2


def split(i):
    """Append address bits in pairs. Old tags extend by zero padding."""
    a = b = 0
    for j in range(levels(i)):
        a |= ((i >> (2*j)) & 1) << j
        b |= ((i >> (2*j+1)) & 1) << j
    return a, b


def join(a, b):
    return sum((((a >> j) & 1) + 2*((b >> j) & 1)) << (2*j)
               for j in range(max(a.bit_length(), b.bit_length())))


def add(left, right):
    return tuple(x ^ y for x, y in zip(left, right, strict=True))


def tag(i, trial, audit=False):
    """Generate the effect of one pilot on the future credit test."""
    if trial not in (1, 2, 3):
        raise ValueError("each binding needs three pilots")
    a, b = split(i)
    if audit:
        u, v = ((a, b), (b, a ^ b), (a ^ b, a))[trial-1]
        return a, b, u, v, trial
    return ((a, 0, a, 1), (0, b, b, 2), (0, 0, a ^ b, 3))[trial-1]


def size(n, audit=False, guard=False):
    return (4 if audit else 3)*levels(n)+2+int(guard)


def lower(n, audit=False, guard=False):
    """Counting bound for full diagnosis, pair-packing for linear repair."""
    count = (7 if n == 3 else 2*n) if guard else n+1
    if audit:
        return (count*(3*n+1)-1).bit_length()
    d = 3
    while comb(d, 2) < 3*n:
        d += 1
    return (count*(d+1)-1).bit_length()


def decode(n, lanes, audit=False):
    """Without audit the pilot's identity is intentionally not recovered."""
    a, b, *check, phase = lanes
    exception = None
    if not phase:
        if any(check):
            raise ValueError("out of model")
    elif audit:
        u, v = check
        x, y = ((u, v), (u ^ v, u), (v, u ^ v))[phase-1]
        if not 1 <= join(x, y) <= n:
            raise ValueError("unknown pilot")
        exception = (join(x, y), phase)
        a, b = a ^ x, b ^ y
    else:
        value, = check
        if phase == 1:
            a ^= value
        if phase == 2:
            b ^= value
    patch = join(a, b)
    if patch > n:
        raise ValueError("unregistered binding")
    return patch, exception


@dataclass
class Ticket:
    """The registry and schedule are shared. Only 'lanes' stores orientations."""

    audit: bool = False
    guard: bool = False

    def __post_init__(self):
        self.lanes = (0,)*(5 if self.audit else 4)
        self.parity = 0

    def observe(self, index, trial, bit):
        if bit not in (0, 1):
            raise ValueError("binary marks only")
        if bit:
            if self.guard:
                self.parity ^= 1
            self.lanes = add(self.lanes, tag(index, trial, self.audit))

    def seal(self, n):
        width = levels(n)
        acc = 0
        for v in self.lanes[:-1]:
            if v >= 1 << width:
                raise ValueError("address overflow")
            acc = (acc << width) | v
        acc = (acc << 2) | self.lanes[-1]
        if self.guard:
            acc = (acc << 1) | self.parity
        return acc.to_bytes((size(n, self.audit, self.guard)+7)//8, "big")

    @classmethod
    def open(cls, n, packed, audit=False, guard=False):
        if len(packed) != (size(n, audit, guard)+7)//8:
            raise ValueError("bad ticket length")
        ticket = cls(audit, guard)
        acc = int.from_bytes(packed, "big")
        if guard:
            ticket.parity, acc = acc & 1, acc >> 1
        phase, acc = acc & 3, acc >> 2
        w = levels(n)
        lanes = []
        for _ in ticket.lanes[:-1]:
            lanes.append(acc & ((1 << w)-1))
            acc >>= w
        if acc:
            raise ValueError("nonzero padding")
        ticket.lanes = (*reversed(lanes), phase)
        return ticket

    def finish(self, n):
        patch, pilot = decode(n, self.lanes, self.audit)
        if self.guard and (self.parity ^ bool(self.lanes[-1])) != bool(patch):
            raise ValueError("multiple conflicting edits")
        return patch, pilot
