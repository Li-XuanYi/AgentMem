"""Turn posteriors on delayed effects into online registers and transfer maps."""

from .design import bit, Equations


def width(k, d):
    return sum(k**i for i in range(d))


def derivative(mask, k, d, event):
    """The extra value contributed by appending one event to the input."""
    out, start = 0, 0
    for i in range(d):
        n = k**i
        block = (mask >> (start+n+event*n)) & ((1 << n)-1)
        out |= block << start
        start += n
    return out


def candidates(k, d, observed):
    """One particular law and a basis of remaining law differences."""
    base = observed.solution()
    return base, tuple(observed.solution(1 << j) ^ base for j in range(k**d)
                       if j not in observed.pivots)


class Basis:
    def __init__(self):
        self.rows = {}

    def insert(self, mask):
        key, result = mask, 0
        while key:
            j = key.bit_length()-1
            if j not in self.rows:
                index = 1 << len(self.rows)
                self.rows[j] = (key, index ^ result)
                return index, True
            v, label = self.rows[j]
            key ^= v
            result ^= label
        return result, False

    def coordinates(self, mask):
        x = 0
        while mask:
            j = mask.bit_length()-1
            if j not in self.rows:
                raise ValueError("cannot reconstruct this new rule")
            row, label = self.rows[j]
            x ^= label
            mask ^= row
        return x


def apply(masks, state):
    return sum(bit(mask, state) << j for j, mask in enumerate(masks))


class Machine:
    """Runtime needs only initial, updates and outputs. Sources aid later migration."""

    def __init__(self, k, d, observed):
        self.k, self.d = k, d
        self.basis = Basis()
        self.sources = []

        def require(mask):
            coord, new = self.basis.insert(mask)
            if new:
                self.sources.append(mask)
            return coord

        base, variants = candidates(k, d, observed)
        start = width(k, d)
        require(1)  # runtime convention: bit 0 is the constant, never stored
        self.outputs = tuple(require(m << start) for m in (base, *variants))
        # Closure under all newly discovered readouts. Walking a growing list
        # is intentional. A later dependency can require another register.
        rows = [[] for _ in range(k)]
        for j, mask in enumerate(self.sources):
            for e in range(k):
                change = require(derivative(mask, k, d, e))
                rows[e].append((1 << j) ^ change)
        self.updates = tuple(tuple(row) for row in rows)
        self.initial = sum((m & 1) << j for j, m in enumerate(self.sources))

    @property
    def size(self):
        return len(self.sources)-1

    def run(self, stream, state=None):
        state = self.initial if state is None else state
        for event in stream:
            state = apply(self.updates[event], state)
        return state

    def pack(self, state):
        return (state >> 1).to_bytes((self.size+7)//8, "little")

    def unpack(self, payload):
        if len(payload) != (self.size+7)//8:
            raise ValueError("wrong record length")
        x = int.from_bytes(payload, "little")
        if x.bit_length() > self.size:
            raise ValueError("invalid padding")
        return 1 | (x << 1)

    def answer(self, state):
        if any(bit(r, state) for r in self.outputs[1:]):
            return None
        return bit(self.outputs[0], state)

    def migration_to(self, updated):
        if (self.k, self.d) != (updated.k, updated.d):
            raise ValueError("a changed alphabet or order requires a new record")
        return tuple(self.basis.coordinates(x) for x in updated.sources)

    def reachable(self):
        todo = [self.initial]
        found = set(todo)
        for state in todo:
            for row in self.updates:
                dest = apply(row, state)
                if dest not in found:
                    found.add(dest)
                    todo.append(dest)
        return found

    def executable_bits(self):
        # Explicit dense rows for the changing bits, plus payload of all readouts.
        return (self.size+1)*(self.k*self.size+len(self.outputs))+self.size


def known(k, d, law):
    eq = Equations()
    for i in range(k**d):
        eq.add(1 << i, (law >> i) & 1)
    return Machine(k, d, eq)
