"""A no-replay compiler for unresolved binary ordered effects.

Each hypothesis is a vector of d*d+d bits. Column j occupies bits jd..jd+d-1.
The final d bits specify a linear readout of symbol parity.
No sequence, query or intermediate predicate is supplied to the compiler.
"""

from collections import deque


def bits(x):
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def dot(x, y):
    return (x & y).bit_count() & 1


def combine(mask, vectors):
    result = 0
    for i in bits(mask):
        result ^= vectors[i]
    return result


class Span:
    """Elimination retaining coordinates in the original independent rows."""
    def __init__(self, rows=()):
        self.pivots = {}
        self.basis = []
        for row in rows:
            self.add(row)

    def reduce(self, x):
        coeff = 0
        while x:
            p = x.bit_length() - 1
            if p not in self.pivots:
                break
            row, c = self.pivots[p]
            x ^= row
            coeff ^= c
        return x, coeff

    def add(self, x):
        rest, c = self.reduce(x)
        if not rest:
            return False
        self.pivots[rest.bit_length() - 1] = rest, c ^ (1 << len(self.basis))
        self.basis.append(x)
        return True

    def coords(self, x):
        rest, c = self.reduce(x)
        if rest:
            raise ValueError("retrofit not implied by the old contract")
        return c

    def solve(self, rhs):
        # Free coordinates are zero.
        x = 0
        for p in sorted(self.pivots):
            row, c = self.pivots[p]
            x |= (dot(rhs, c) ^ dot(x, row)) << p
        return x

    def kernel(self, d):
        for i in range(d):
            if i not in self.pivots:
                rhs = sum(((v >> i) & 1) << j for j, v in enumerate(self.basis))
                yield self.solve(rhs) ^ (1 << i)


def pair(i, j, d):
    return 1 << (i + d * j)


def columns(w, d):
    return tuple((w >> (j*d)) & ((1 << d) - 1) for j in range(d))


def ordered(w, parity, d):
    """Answer on the increasing word with this given parity."""
    return dot(w >> (d*d), parity) ^ (sum(dot((w >> (j*d)) & ((1 << j) - 1), parity)
               for j in bits(parity)) & 1)


class Machine:
    """State is a single integer. Compilation scratch depends only on rules."""
    def __init__(self, d, rules):
        if d < 1:
            raise ValueError("empty alphabet")
        self.d = d
        self.space = Span(rules)
        if any(w < 0 or w.bit_length() > d*d+d for w in self.space.basis):
            raise ValueError("bad rule width")
        self.u = Span(c for w in self.space.basis for c in columns(w, d))
        self.effects = []
        self.sig = Span()
        residuals = []
        for w in self.space.basis:
            if self.sig.add(self.signature(w)):
                self.effects.append(w)
            else:
                residuals.append(self.residual(w)[1])
        # A zero-loop functional is a quadratic of parity. On the null
        # space of all derivative directions it reduces to a linear form.
        for w in residuals:
            correction = 0
            for v in self.u.kernel(d):
                if ordered(w, v, d):
                    # v has exactly one free coordinate.
                    correction |= sum(1 << j for j in bits(v) if j not in self.u.pivots)
            self.u.add(correction)
        self.r = len(self.u.basis)
        self.mask = (1 << self.r) - 1
        self.null = tuple(self.u.kernel(d))
        self.width = self.r + len(self.effects)
        self.write = tuple(sum(((v >> j) & 1) << i for i, v in enumerate(self.u.basis))
                           for j in range(d))
        self.gates = tuple(tuple(self.u.coords(c) for c in columns(w, d))
                           for w in self.effects)
        self.bias = tuple(w >> (d*d) for w in self.effects)

    @property
    def capacity(self):
        return len(self.effects) + self.r * (self.r + 1) // 2

    def residual(self, w):
        c = self.sig.coords(self.signature(w))
        return c, w ^ combine(c, self.effects)

    def check(self, w):
        """Check any requested new program, even outside the training span."""
        if w < 0 or w.bit_length() > self.d**2 + self.d:
            raise ValueError("invalid rule")
        for col in columns(w, self.d):
            self.u.coords(col)
        _, rest = self.residual(w)
        if any(ordered(rest, v, self.d) for v in self.null):
            raise ValueError("unrecoverable hidden parity")

    def reserve(self, budget):
        """At stream start, buy the most independent future linear/quadratic
        rules per fixed state budget, subject to the original contract.
        """
        d = self.d
        if not self.width <= budget <= d + d*(d+1)//2:
            raise ValueError("outside feasible budget")
        extra = []
        space = Span(self.u.basis)
        sig = Span(self.sig.basis)
        for i in range(d):
            if len(extra) + self.width < budget and space.add(1 << i):
                extra.append(1 << (d*d + i))
        for i in range(d):
            for j in range(i, d):
                if len(extra) + self.width < budget and sig.add(pair(i, j, d)):
                    extra.append(pair(i, j, d))
        return Machine(d, self.space.basis + extra)

    def signature(self, w):
        d = self.d
        # The independent loop effects and the unseen parity effects.
        col = columns(w, d)
        loop = 0
        for j, c in enumerate(col):
            for i in bits(c):
                loop ^= pair(min(i, j), max(i, j), d)
        return loop

    def step(self, state, j):
        if not 0 <= j < self.d:
            raise ValueError("out of alphabet")
        change = self.write[j]
        for i, gate in enumerate(self.gates):
            change |= (dot(state, gate[j]) ^ ((self.bias[i] >> j) & 1)) << (self.r + i)
        return state ^ change

    def run(self, events, state=0):
        for j in events:
            state = self.step(state, j)
        return state

    def answer(self, state, w):
        self.check(w)
        c, redundant = self.residual(w)
        return dot(c, state >> self.r) ^ ordered(redundant, self.u.solve(state & self.mask), self.d)

    def migrate(self, state, new):
        if self.d != new.d:
            raise ValueError("different alphabet")
        for w in new.space.basis:
            self.check(w)
        data = sum(dot(state, self.u.coords(v)) << i for i, v in enumerate(new.u.basis))
        return data | sum(self.answer(state, w) << (new.r + i)
                          for i, w in enumerate(new.effects))

    def shortest_test(self, left, right):
        """Return a learned rule and a suffix exposing a lost distinction."""
        if left == right:
            return None
        for suffix in [()] + [(j,) for j in range(self.d)]:
            a, b = self.run(suffix, left), self.run(suffix, right)
            for w in self.space.basis:
                if self.answer(a, w) != self.answer(b, w):
                    return w, suffix
        raise AssertionError("unobservable bit")

    def enumerate_states(self):
        queue, seen = deque([0]), {0}
        while queue:
            state = queue.popleft()
            for j in range(self.d):
                nxt = self.step(state, j)
                if nxt not in seen:
                    queue.append(nxt)
                    seen.add(nxt)
        return seen

    def pack(self):
        """Shared description. Compile transition tables from these bytes."""
        matrices = sum(w << (self.d*(self.d+1)*i) for i, w in enumerate(self.space.basis))
        return (self.d.to_bytes(2, "little") + len(self.space.basis).to_bytes(2, "little")
                + matrices.to_bytes((len(self.space.basis)*self.d*(self.d+1)+7)//8, "little"))


class Version:
    """Affine space of possible effects from unpaired final binary returns."""
    def __init__(self, d):
        self.d = d
        self.constraints = Span()
        self.rhs = 0

    def programs(self):
        return (self.constraints.solve(self.rhs), *self.constraints.kernel(self.d**2))

    def observe(self, machine, state, action, success):
        # A complete job contributes a single affine measurement. A new
        # equation can be assembled without a trace even after a migration.
        label = int(action == success)
        origin, *basis = self.programs()
        residual = label ^ machine.answer(state, origin)
        # Choose the canonical representative of the new functional on the
        # current null space. Correct its intercept at the affine origin.
        free = [j for j in range(self.d**2) if j not in self.constraints.pivots]
        row = sum(machine.answer(state, w) << i for w, i in zip(basis, free))
        if not row:
            if residual:
                raise ValueError("contradictory feedback")
            return False
        self.rhs |= (residual ^ dot(origin, row)) << len(self.constraints.basis)
        if not self.constraints.add(row):
            raise AssertionError("expected an informative row")
        return True
