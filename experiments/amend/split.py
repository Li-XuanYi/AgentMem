"""Find independent credit experiments by projecting learned transitions."""

from dataclasses import dataclass
from itertools import combinations, product

from .compiler import compile_rule
from .learn import Machine


@dataclass(frozen=True)
class Channel:
    labels: tuple
    columns: tuple
    factor: Machine
    program: object

    def feed(self, word, memory=(0, 0, 0)):
        return self.program.packed((self.columns[x] for x in word), memory)


def factors(m):
    """All nonconstant binary quotients. No terminal predicate assumed on a factor."""
    for rest in product((0, 1), repeat=len(m.move) - 1):
        labels = (0,) + rest
        if 1 not in labels:
            continue
        cols, index, valid = [], [], True
        for x in m.letters:
            col = [None, None]
            for q in m.states:
                image = tuple(labels[r] for r in m.move[q][x])
                k = labels[q]
                if col[k] not in (None, image):
                    valid = False
                    break
                col[k] = image
            if not valid:
                break
            if col not in cols:
                cols.append(col)
            index.append(cols.index(col))
        if valid:
            yield labels, tuple(index), Machine(tuple(zip(*cols)), (0, 1), ((),))


def split(m):
    """Smallest separating family among synthesizable binary quotients."""
    pool = []
    for labels, columns, factor in factors(m):
        prog, _ = compile_rule(factor)
        if prog:
            pool.append(Channel(labels, columns, factor, prog))
    for k in range(1, len(pool) + 1):
        for team in combinations(pool, k):
            if len(set(zip(*(c.labels for c in team)))) == len(m.move):
                return team
    return ()


def read(m, team, records, mask):
    possible = []
    for c, (q, bits, n) in zip(team, records, strict=True):
        digits = tuple(map(int, format(bits, f"0{n}b"))) if n else ()
        possible.append(c.program.decode(c.factor, (q, digits), mask))
    return {s for s in m.states if all(c.labels[s] in ys
                                      for c, ys in zip(team, possible))}


def certify_filters(m, team):
    """Recognize a hard subalphabet up to independently discovered bit names."""
    if not team or len(set(zip(*(c.labels for c in team)))) != len(m.move):
        return False
    if any(any(c.factor.move[1][x] != (1, 1) for x in c.factor.letters) for c in team):
        return False
    vectors = set()
    for x in m.letters:
        pairs = [c.factor.move[0][c.columns[x]] for c in team]
        if all(sum(t) == 1 for t in pairs):
            vectors.add(tuple(t.index(0) for t in pairs))
    return len(vectors) == 2 ** len(team)
