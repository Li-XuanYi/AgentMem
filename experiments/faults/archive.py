"""Synthesize an archive and reproducible probes from an observed decision.

No tests, slots, comparison fields or logical gates are specified as candidates.
Enumerate all width-two time-dependent deterministic controllers on small blocks.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product


def run(gates, bits):
    state = 0
    for gate, bit in zip(gates, bits, strict=True):
        state = (gate >> (2*state+bit)) & 1
    return state


def unpack(i, d):
    return tuple((i >> j) & 1 for j in reversed(range(d)))


@lru_cache(maxsize=3)
def controllers(length):
    # Truth table bits are indexed by the integer encoding of the input word.
    # Expand each prefix to its two children. One witness per truth table.
    bank = {0: ()}
    for i in range(length):
        n = 1 << i
        even = ((1 << (2*n))-1)//3
        next_bank = {}
        for mask, seq in bank.items():
            yes = sum(((mask >> j) & 1) << (2*j) for j in range(n))
            no = even ^ yes
            for op in range(16):
                table = ((no if op & 1 else 0) | (2*no if op & 2 else 0)
                         | (yes if op & 4 else 0) | (2*yes if op & 8 else 0))
                next_bank.setdefault(table, seq+(op,))
        bank = next_bank
    return bank


@lru_cache(maxsize=3)
def symmetric(d):
    n = 1 << d
    masks = []
    for mask, gates in controllers(2*d).items():
        if mask & 1:  # a test and its complement contain equivalent information
            continue
        if all(((mask >> (x*n+y)) ^ (mask >> (y*n+x))) & 1 == 0
               for x in range(n) for y in range(x)):
            masks.append((tuple((mask >> i) & 1 for i in range(n*n)), gates))
    return tuple(masks)


def quotient(keys):
    by_key = {}
    return tuple(by_key.setdefault(x, len(by_key)) for x in keys)


def same_fibers(labels, values):
    seen = {}
    return all(seen.setdefault(x, y) == y for x, y in zip(labels, values))


def equivalence(labels, n):
    c = quotient(tuple(labels[i:i+n]) for i in range(0, n*n, n))
    return c if all(labels[i*n+j] == (c[i] == c[j])
                    for i, j in product(range(n), repeat=2)) else None


def point(word):
    # Constant one initialized by the first gate. Thereafter keep conjunction.
    return (1 << word[0],)+tuple(1 << (2+b) for b in word[1:])


def unordered_probe(d, address):
    n = 1 << d
    x, y = divmod(address, n)
    return (point(unpack(x, d)+unpack(y, d)), point(unpack(y, d)+unpack(x, d)))


def trits(i, d):
    bits = unpack(i, 2*d)
    return tuple(a+b for a, b in zip(bits[:d], bits[d:]))


@dataclass(frozen=True)
class Archive:
    mode: str
    dimension: int
    labels: tuple
    probes: tuple
    values: tuple
    obstruction: tuple = ()

    @property
    def size(self):
        return 1+max(self.labels)


def synthesize(d, answers):
    """Exact at the equality rank bound and on the feasibility boundary.

    The general subcube construction is sufficient, not guaranteed minimal.
    """
    n = 1 << d
    if any(answers[i*n+j] != answers[j*n+i] for i, j in product(range(n), repeat=2)):
        raise ValueError("order-sensitive response")
    pool = symmetric(d)
    diag = equivalence(answers, n)
    if diag is not None and max(diag) >= 2:
        pairs = [(diag[i], diag[j]) for i, j in product(range(n), repeat=2)]
        finalists = [(a, g) for a, g in pool if same_fibers(pairs, a)
                     and not any(a[i*n+i] for i in range(n))]
        groups = quotient(zip(*(a for a, _ in finalists)))
        if max(groups) == max(diag) and same_fibers(groups, answers):
            ids = [groups.index(i) for i in range(1+max(groups))]
            vals = tuple(tuple(1-2*a[j] for j in ids) for a, _ in finalists)
            if len(vals) != len(ids) or not all(
                    sum(x*y for x, y in zip(v, u)) == len(ids)*int(i == j)
                    for i, v in enumerate(vals) for j, u in enumerate(vals)):
                raise AssertionError("not an orthogonal bank")
            return Archive("tight", d, groups, tuple(g for _, g in finalists), vals)
    groups = quotient(trits(i, d) for i in range(n*n))
    if same_fibers(groups, answers):
        ids = [groups.index(i) for i in range(max(groups)+1)]
        return Archive("sufficient", d, groups, tuple(g for _, g in pool),
                       tuple(tuple(1-2*a[i] for i in ids) for a, _ in pool))
    for i, j in product(range(n*n), repeat=2):
        if groups[i] == groups[j] and answers[i] != answers[j]:
            if any(a[i] != a[j] for a, _ in pool):
                raise AssertionError("one-bit counterexample")
            pairs = quotient(tuple(sorted(divmod(k, n))) for k in range(n*n))
            ids = [pairs.index(k) for k in range(1+max(pairs))]
            return Archive("two", d, pairs, tuple(unordered_probe(d, k) for k in ids),
                           tuple(tuple(int(i == j) for j in ids) for i in ids), (i, j))
    raise AssertionError("expected a witness")
