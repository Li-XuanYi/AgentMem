"""Compile terminal-credit tests under an explicit compression interface.

Each probe is an ordinary finite stochastic update, reused at every event
within the phase. The learner can ask for an arbitrary product test without
being able to choose the input stream. The construction prioritizes span,
not sample efficiency.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import prod


def capacity(k, ports=(), *, fixed=False):
    """ports[i] is 0 (reset on entry) or 1 (two possible entry states)."""
    if k < 2 or not set(ports) <= {0, 1}:
        raise ValueError("k >= 2 and binary interfaces required")
    if fixed:
        if 0 in ports:
            raise ValueError("a complete external reset erases the prefix")
        return 1 + (1+len(ports))*(2*k-3)
    return (1+len(ports))*(2*k-1)-1+sum(ports[:-1])


def trail(nodes):
    for i, x in enumerate(nodes):
        if i:
            yield nodes[i-1], x
        yield x, x


@dataclass(frozen=True)
class Probe:
    k: int
    ports: tuple
    directions: tuple  # (source row, positive column, negative column)
    finish: int
    boundaries: tuple  # (after this many inputs, +col, next positive, next negative)
    sign: int

    @property
    def size(self):
        return self.k*(len(self.ports)+1)

    @property
    def scale(self):
        # Each source row occurs at most twice. Reserve exactly equal mass
        # at both endpoints of each signed direction before perturbation.
        return F(1, 4)**len(self.directions)

    def amplitudes(self, disjoint=False):
        """Max-product fixed magnitudes for this set of row directions.

        If the features using one source row have disjoint supports and
        values in {0,1}, we can recenter the row at each symbol instead.
        """
        rows = [u for u, _, _ in self.directions]
        return tuple(F(1, 2 if disjoint else 2*rows.count(u)) for u in rows)

    def step(self, distribution, features, signs, *, optimize=False, disjoint=False):
        """Apply the same stochastic matrix to any input with these features."""
        if len(features) != len(self.directions) or len(signs) != len(features):
            raise ValueError("one bounded feature per direction required")
        result = list(distribution)
        weights = (self.amplitudes(disjoint) if optimize or disjoint
                   else (F(1, 4),)*len(self.directions))
        active = set()
        for (u, plus, minus), f, s, amp in zip(self.directions, features, signs, weights):
            if abs(f) > 1 or abs(s) != 1:
                raise ValueError("features in [-1,1], signs in {-1,1}")
            if disjoint:
                if f not in (0, 1) or (f and u in active):
                    raise ValueError("need disjoint indicators within each row")
                if not f:
                    continue
                active.add(u)
            mass = distribution[u] * amp
            result[u] -= 2*mass
            result[plus] += mass*(1+s*f)
            result[minus] += mass*(1-s*f)
        return result

    def response(self, word, functions, signs, **options):
        # Integrate over one mutable machine state for exact checks only.
        # External cuts in the fixed design are the only access to a clock.
        vector = [F(1)] + [F(0)]*(self.size-1)
        switches = {t: (i, j, z) for t, i, j, z in self.boundaries}
        for t, x in enumerate(word, 1):
            vector = self.step(vector, tuple(f(x) for f in functions), signs, **options)
            if t in switches:
                i, j, z = switches[t]
                q = vector[i]
                vector = [F(0)]*self.size
                vector[j], vector[z] = q, 1-q
        return vector[self.finish]

    def extract(self, word, functions, *, optimize=False, disjoint=False):
        """Population finite difference, exponential. No efficiency claim."""
        scale = prod(self.amplitudes(disjoint)) if optimize or disjoint else self.scale
        total = sum(prod(signs)*self.response(word, functions, signs, optimize=optimize,
                                               disjoint=disjoint)
                    for signs in product((-1, 1), repeat=len(self.directions)))
        return self.sign*total / (2**len(self.directions)*scale)

    def coefficients(self):
        """Check all nonzero ordered products without expanding input words."""
        n = len(self.directions)
        frontier = {(0, ()): {0: 1}}
        cuts = {t: (i, j, z) for t, i, j, z in self.boundaries}
        # Phases can only advance. If a term has left an unconsumed row
        # in an earlier phase, no completion of that order can contribute.
        earlier = {p: sum(1 << i for i, (u, _, _) in enumerate(self.directions)
                          if u//self.k < p) for p in range(len(self.ports)+1)}
        for t in range(1, n+1):
            new = {}
            for (mask, order), vec in frontier.items():
                for idx, (i, j, z) in enumerate(self.directions):
                    if (mask >> idx) & 1 or not vec.get(i):
                        continue
                    nxt = {j: vec[i], z: -vec[i]}
                    if t in cuts:
                        a, b, c = cuts[t]
                        if not nxt.get(a):
                            continue
                        nxt = {b: nxt[a], c: -nxt[a]}
                    updated = mask | (1 << idx)
                    if earlier[min(nxt)//self.k] & ~updated:
                        continue
                    new[updated, order+(idx,)] = nxt
            frontier = new
        return {o: v[self.finish] for (_, o), v in frontier.items() if v.get(self.finish)}


def compile_test(k, ports=(), *, fixed=False, length=None):
    """Realize a product-functional query with the requested number of factors."""
    ports = tuple(ports)
    limit = capacity(k, ports, fixed=fixed)
    n = limit if length is None else length
    if not 1 <= n <= limit:
        raise ValueError("outside the universal guarantee")
    # Use the shortest sufficient prefix of the available phases.
    r = next(i for i in range(1, len(ports)+2)
             if n <= capacity(k, ports[:i-1], fixed=fixed))
    ports = ports[:r-1]
    moves, cuts, sign = [], [], 1
    for i in range(r):
        base = k*i
        pending = n-len(moves)
        if fixed or i == r-1:
            if fixed and i:
                # Start with the signed difference of entry states 0 and 1.
                ref = base+1
                chain = [base] + list(range(base+2, base+k))
                options = list(trail(chain))
            else:
                ref = base
                options = [(base, base+1)] + list(trail(list(range(base+1, base+k))))
            length_i = min(pending, len(options))
            for a, b in options[:length_i]:
                moves.append((a, b, ref))
            finish = moves[-1][1]
            if i < r-1:
                cuts.append((len(moves), finish, base+k, base+k+1))
        else:
            # The last internal interface doesn't need a transmitted bit.
            extra = int(i < r-2 and ports[i])
            count = min(2*k-1, pending-1-extra)
            if count < 1:
                raise ArithmeticError("phase allocation")
            steps = list(trail(list(range(base, base+k))))[:count]
            for a, b in steps:
                moves.append((a, b, base+k))
            if extra:
                moves.append((steps[-1][1], base+k, base+k+1))
            else:
                sign *= -1
    assert len(moves) == n
    return Probe(k, ports, tuple(moves), finish, tuple(cuts), sign)


def verify():
    checked = 0
    for k in (2, 3, 4):
        for r in (1, 2, 3, 4):
            for ports in product((0, 1), repeat=r-1):
                for fixed in ((False, True) if all(ports) else (False,)):
                    for n in range(1, capacity(k, ports, fixed=fixed)+1):
                        p = compile_test(k, ports, fixed=fixed, length=n)
                        assert p.coefficients() == {tuple(range(n)): p.sign}, (n, p)
                        checked += 1
    return checked


if __name__ == "__main__":
    print(verify())
