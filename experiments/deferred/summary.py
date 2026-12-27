"""Sufficient statistics for rules specified after the input has expired.

A bitset encodes a row over F2. The lowest block of tensor(x, p) is x.
The remaining blocks are copies of x switched by bits of p.
"""

from dataclasses import dataclass


def dot(a, b):
    return (a & b).bit_count() & 1


def indices(x):
    while x:
        bit = x & -x
        yield bit.bit_length() - 1
        x -= bit


def tensor(x, p, width):
    out = x
    for i in indices(p):
        out |= x << (width * (i + 1))
    return out


def linear(columns, x):
    out = 0
    for i in indices(x):
        out ^= columns[i]
    return out


def lift(columns, target, start=0):
    """Linear map on tensors for a change of coordinates and prefix offset."""
    return (tuple(tensor(x, start, target) for x in columns) +
            tuple(tensor(x, y, target) ^ x for y in columns for x in columns))


def independent(rows):
    pivots = {}
    for vector, point in rows:
        v = vector
        while v:
            i = v.bit_length()
            if i not in pivots:
                pivots[i] = v
                yield vector, point
                break
            v ^= pivots[i]


@dataclass(frozen=True)
class Rule:
    reset: int
    value: int
    flip: int

    def step(self, state, x):
        return dot(self.value, x) if dot(self.reset, x) else state ^ dot(self.flip, x)


class Record:
    """The prefixes *before* an event feed all conditional layers in parallel."""

    def __init__(self, width, levels=1):
        if width < 1 or levels < 0:
            raise ValueError("invalid width or depth")
        self.widths = [width]
        for _ in range(levels):
            last = self.widths[-1]
            self.widths.append(last * (last + 1))
        self.totals = [0] * (levels+1)
        self.rows = []  # (retained vector, prefix XOR through that occurrence)

    def append(self, x):
        if x < 0 or x.bit_length() > self.widths[0]:
            raise ValueError("input does not fit")
        for i, width in enumerate(self.widths):
            prefix = self.totals[i]
            self.totals[i] ^= x
            if i < len(self.widths)-1:
                x = tensor(x, prefix, width)
        self.rows = list(independent([(x, self.totals[-1]), *self.rows]))

    def read(self, rule, start=0):
        for v, point in self.rows:
            if dot(rule.reset, v):
                return dot(rule.value, v) ^ dot(rule.flip, self.totals[-1] ^ point)
        return start ^ dot(rule.flip, self.totals[-1])

    def transformed(self, target, levels, columns, prefix=None):
        # Works both for dropping one deferred layer and for mapping its
        # entire remaining expansion through an already processed prefix.
        out = Record(target, levels)
        if prefix is not None and out.widths != prefix.widths:
            raise ValueError("incompatible summaries")
        for i, width in enumerate(out.widths):
            start = 0 if prefix is None else prefix.totals[i]
            out.totals[i] = start ^ linear(columns, self.totals[i-len(out.widths)])
            if i < levels:
                columns = lift(columns, width, start)
        start = 0 if prefix is None else prefix.totals[-1]
        rows = [(linear(columns, v), start ^ linear(columns, p)) for v, p in self.rows]
        if prefix is not None:
            rows.extend(prefix.rows)
        out.rows = list(independent(rows))
        return out

    def concat(self, other):
        k = self.widths[0]
        return other.transformed(k, len(self.widths)-1, tuple(1 << i for i in range(k)), self)

    def install(self, gate):
        """Specialize one reversible bit; all subsequent layers remain deferred.

        The returned record's future input is x tagged by that bit before x.
        """
        k = self.widths[0]
        if len(self.widths) < 2 or gate < 0 or gate.bit_length() > k:
            raise ValueError("no layer available or invalid gate")
        columns = tuple(1 << i for i in range(k)) + tuple(
            ((1 << (k+i)) if (gate >> j) & 1 else 0)
            for j in range(k) for i in range(k))
        return dot(self.totals[0], gate), self.transformed(2*k, len(self.widths)-2, columns)

    def base(self):
        """Project away all tags. No valid future split needs a fresh replay."""
        return self.transformed(self.widths[0], 0,
                                tuple(1 << i for i in range(self.widths[0])) +
                                (0,)*(self.widths[-1]-self.widths[0]))

    def pack(self):
        # Fixed header external to the record: width and number of future layers.
        m = self.widths[-1]
        stream = len(self.rows)
        n = m.bit_length()
        for width, x in zip(self.widths, self.totals):
            stream |= x << n
            n += width
        for v, p in self.rows:
            stream |= (v | (p << m)) << n
            n += 2*m
        return stream.to_bytes((n+7)//8, "little")

    @classmethod
    def unpack(cls, width, levels, blob):
        record = cls(width, levels)
        m = record.widths[-1]
        stream = int.from_bytes(blob, "little")
        n = m.bit_length()
        count = stream & ((1 << n)-1)
        if count > m or len(blob) != (n + sum(record.widths)+2*m*count+7)//8:
            raise ValueError("invalid length")
        stream >>= n
        for i, w in enumerate(record.widths):
            record.totals[i] = stream & ((1 << w)-1)
            stream >>= w
        mask = (1 << m)-1
        for _ in range(count):
            record.rows.append((stream & mask, (stream >> m) & mask))
            stream >>= 2*m
        if stream:
            raise ValueError("invalid padding")
        return record


def consume(width, stream, levels=1):
    record = Record(width, levels)
    for x in stream:
        record.append(x)
    return record


def run(stream, width, gates, rule):
    """Direct reference interpreter. Never used to fit a rule."""
    h = [0]*len(gates)
    state = 0
    for vector in stream:
        for i, gate in enumerate(gates):
            old = h[i]
            h[i] ^= dot(vector, gate)
            vector |= (old*vector) << (width << i)
        state = rule.step(state, vector)
    return state


def functional(equations):
    pivots = {}
    for x, b in equations:
        while x:
            p = x.bit_length()
            if p not in pivots:
                pivots[p] = x, b
                break
            y, c = pivots[p]
            x ^= y
            b ^= c
        if not x and b:
            raise ValueError("inconsistent scalar tests")
    mask = 0
    for j, (x, b) in sorted(pivots.items()):
        if dot(mask, x) != b:
            mask |= 1 << (j-1)
    return mask


def separate(left, right):
    """Return a distinguishing rule for any unequal base summaries."""
    if left.widths != right.widths or len(left.widths) != 1:
        raise ValueError("compare equally sized base records after specialization")
    delta = left.totals[0] ^ right.totals[0]
    if delta:
        return Rule(0, 0, delta & -delta)
    common = []
    for i in range(max(len(left.rows), len(right.rows))):
        a, x = left.rows[i] if i < len(left.rows) else (0, 0)
        b, y = right.rows[i] if i < len(right.rows) else (0, 0)
        if (a, x) == (b, y):
            common.append((a, 0))
            continue
        reset = functional(common+[(z, 1) for z in {a, b} if z])
        if a != b:
            return Rule(reset, (a ^ b) & -(a ^ b), 0)
        return Rule(reset, 0, (x ^ y) & -(x ^ y))
    return None
