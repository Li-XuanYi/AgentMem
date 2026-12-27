"""Construct same-task credit measurements. Operations here use only public events."""

from dataclasses import dataclass


def bit(x, y):
    return (x & y).bit_count() & 1


def bits(v):
    while v:
        u = v & -v
        yield u.bit_length()-1
        v ^= u


def increment(levels, k, letter):
    """Append one event, with the first letter of a word least significant."""
    for i in reversed(range(1, len(levels))):
        levels[i] ^= levels[i-1] << (letter * k**(i-1))


def signature(k, d, word):
    levels = [1] + [0]*d
    for e in word:
        increment(levels, k, e)
    return tuple(levels)


def independent(pivots, v):
    while v:
        p = v.bit_length()-1
        if p not in pivots:
            pivots[p] = v
            return True
        v ^= pivots[p]
    return False


class Equations:
    def __init__(self):
        self.pivots = {}

    def reduce(self, row, rhs=0):
        while row:
            j = row.bit_length()-1
            if j not in self.pivots:
                break
            x, y = self.pivots[j]
            row ^= x
            rhs ^= y
        return row, rhs

    def add(self, row, rhs):
        row, rhs = self.reduce(row, rhs)
        if row:
            self.pivots[row.bit_length()-1] = row, rhs
        elif rhs:
            raise ValueError("inconsistent feedback")

    def solution(self, free=0):
        if free and any(free & (1 << j) for j in self.pivots):
            raise ValueError("must choose free coordinates")
        out = free
        for p, (x, y) in sorted(self.pivots.items()):
            if bit(x, out) != y:
                out ^= 1 << p
        return out

    def alternatives(self, query):
        """Two explanations which disagree on query, or the unique predicted bit."""
        rem, y = self.reduce(query)
        if not rem:
            return y
        j = rem.bit_length()-1
        return self.solution(), self.solution(1 << j)


def join(a, size_a, b):
    result = 0
    for j in bits(b):
        result |= a << (size_a*j)
    return result


@dataclass(frozen=True)
class Atom:
    degree: int
    response: int
    path: tuple


def complete(word, degree, order):
    """Return ordinary forward events that undo the word through degree 'order'."""
    repeats = (1 << (order//degree).bit_length())-1
    return word*repeats


def primitives(k, d):
    """Generate leading single-excursion contrasts through degree d."""
    pool = {1: [Atom(1, 1 << e, (e,)) for e in range(k)]}
    for n in range(2, d+1):
        seen, chosen = {}, []
        for i in range(1, n//2+1):
            for x in pool[i]:
                for y in pool[n-i]:
                    a = join(x.response, k**i, y.response)
                    if x == y:
                        lead = a
                        suffix = ()
                    else:
                        lead = a ^ join(y.response, k**(n-i), x.response)
                        suffix = complete(x.path, i, n) + complete(y.path, n-i, n)
                    if independent(seen, lead):
                        chosen.append(Atom(n, lead, x.path+y.path+suffix))
        pool[n] = chosen
    return [a for block in pool.values() for a in block]


@dataclass(frozen=True)
class Test:
    # A single timeline. Each successive fragment ends in exactly one decision.
    fragments: tuple
    direction: int

    @property
    def events(self):
        return sum(map(len, self.fragments))

    def row(self, k, d):
        levels, out = [1]+[0]*d, [0]*(d+1)
        for fragment in self.fragments:
            for e in fragment:
                increment(levels, k, e)
            for j, v in enumerate(levels):
                out[j] ^= v
        return tuple(out)


def synthesize(k, factors):
    """Differentiate the measured effect of an entire earlier test."""
    probe, value = ((),), 1
    for atom in reversed(factors):
        # Start the second copy with the chosen leading displacement. Only the
        # first 'degree' levels of the intervening movement can affect it.
        stride = sum(probe, ())
        extra = () if not any(signature(k, atom.degree, stride)[1:]) else complete(
            stride, 1, atom.degree)
        probe = probe + (extra+atom.path,) + probe[1:]
        value = join(atom.response, k**atom.degree, value)
    return Test(probe, value)


def design(k, d):
    if k < 1 or d < 1:
        raise ValueError("positive alphabet and order required")
    atoms = primitives(k, d)
    # Weight-limited distinct ordered products. Pruning is important for d>3.
    def visit(start, wanted, picked):
        if wanted == 0:
            yield synthesize(k, picked)
        else:
            for i in range(start, len(atoms)):
                a = atoms[i]
                if a.degree > wanted:
                    break
                yield from visit(i+1, wanted-a.degree, (*picked, a))
    return sorted(visit(0, d, ()), key=lambda t: (len(t.fragments), t.events, t.direction))
