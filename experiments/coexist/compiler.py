"""Solve finite protection constraints; no fixture identities or hidden rewards."""

from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache


@dataclass(frozen=True)
class Contract:
    n: int
    old: tuple
    probes: tuple


def anchor(g):
    graph = set(g.old)
    return next(c for c in combinations(range(g.n), 4)
                if set(combinations(c, 2)) <= graph)


@lru_cache(maxsize=None)
def possible(d):
    return tuple(sum(1 << v for v in c) for c in combinations(range(4*d), d))


def bits(mask):
    return tuple(i for i in range(mask.bit_length()) if mask & (1 << i))


def solve(g, d, want=(), *, exhaustive=False):
    """State columns for d immutable side values. A mutable orbit uses each column.

    New requests are either fully separated or have identical columns, so that
    the side value has a valid readout on every request. This normal form is
    complete on the proved family. Elsewhere it is only a sufficient class.
    """
    want = set(want)
    adj = [set() for _ in range(g.n)]
    equal = [set() for _ in range(g.n)]
    for i, j in g.old:
        adj[i].add(j)
        adj[j].add(i)
    for a, (i, j) in enumerate(g.probes):
        target = adj if a in want else equal
        target[i].add(j)
        target[j].add(i)
    initial = [possible(d)] * g.n
    for j, x in enumerate(anchor(g)):
        initial[x] = (((1 << d)-1) << (j*d),)
    # Constraint propagation on opaque input labels. No inference about how
    # the contract was generated.
    def visit(domains, queue):
        while queue:
            v = queue.pop()
            for u in adj[v] | equal[v]:
                ds = domains[u]
                if u in adj[v]:
                    ds = tuple(x for x in ds if any(not x & y for y in domains[v]))
                if u in equal[v]:
                    ds = tuple(x for x in ds if x in domains[v])
                if not ds:
                    return
                if domains[u] != ds:
                    domains[u] = ds
                    queue.append(u)
        candidates = [i for i, domain in enumerate(domains) if len(domain) > 1]
        if not candidates:
            yield tuple(bits(s[0]) for s in domains)
            return
        i = min(candidates, key=lambda j: (len(domains[j]), -len(adj[j]), j))
        for q in domains[i]:
            updated = domains.copy()
            updated[i] = (q,)
            yield from visit(updated, [i])

    result = visit(initial, list(range(g.n)))
    return list(result) if exhaustive else next(result, None)


def catalogue(g, d):
    """Ask the solver which candidate experiments are feasible."""
    out = {}
    for k in range(len(g.probes)+1):
        for subset in combinations(range(len(g.probes)), k):
            table = solve(g, d, subset)
            if table is not None:
                out[subset] = table
    return out


def transition(table, h, possible_inputs, rewrite, move):
    """Compile a raw update to a map of current codes, refusing conflicting images.

    rewrite is the public record transformation on a declared precondition.
    move transforms the *logical* side state, not an encoded state.
    """
    image = [-1] * (4 * len(table[0]) * h)
    for x in possible_inputs:
        for r, column in enumerate(table[x]):
            for z in range(h):
                m = h*column + z
                new_r, new_z = divmod(move[h*r+z], h)
                y = table[rewrite[x]][new_r]*h + new_z
                if image[m] not in (-1, y):
                    return None
                image[m] = y
    return tuple(image)


class Program:
    """Write, update, read, and a terminal statistic synthesized from a single table."""

    def __init__(self, g, table, reference=None):
        # For a newly arriving comparison (reference, x), force the same lane
        # on overlapping columns. This works even when x has never been asked for.
        if reference is not None:
            def align(row):
                unused = iter(sorted(set(row) - set(table[reference])))
                return tuple(c if c in row else next(unused) for c in table[reference])
            table = tuple(align(row) for row in table)
        self.n, self.columns = g.n, table
        self.h = 4 // len(table[0])
        self.write = tuple(tuple(col*self.h+z for col in row for z in range(self.h))
                           for row in table)
        self.old, self.tests = [], []
        for protected, pairs in ((True, g.old), (False, g.probes)):
            for pair in pairs:
                decode = {}
                for endpoint, x in enumerate(pair):
                    for y, m in enumerate(self.write[x]):
                        if m in decode:
                            assert not protected and decode[m][1] == y
                            decode[m] = (0, y)
                        else:
                            decode[m] = (1-2*endpoint, y)
                (self.old if protected else self.tests).append(decode)
        move = tuple(self.h*(i // self.h)+(i+1) % self.h for i in range(4))
        self.advance = transition(table, self.h, range(self.n), range(self.n), move)
        assert self.advance is not None

    def read(self, pair, m):
        """Infer what the public request and code prove. Zero means ambiguous."""
        hits = [(1-2*i, row.index(m)) for i, x in enumerate(pair)
                if m in (row := self.write[x])]
        if len(hits) == 1:
            return hits[0]
        if len(hits) != 2 or hits[0][1] != hits[1][1]:
            raise ValueError("incompatible request or code")
        return 0, hits[0][1]

    def replace(self, pair, destinations):
        """A notice narrows the previous record to two possibilities before a rewrite."""
        return transition(self.columns, self.h, pair, dict(zip(pair, destinations)), range(4))

    def credit(self, q, m, action, reward):
        direction, side = self.tests[q][m]
        return direction * action * (2*reward-1), side
