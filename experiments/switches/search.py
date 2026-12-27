"""Clockless, terminal-only controller synthesis on an opaque alphabet.

The probe is an entire update table. We search table entries directly.
No named predicates, matching operators, field paths or query labels
are inputs to the optimizer. The environment fixes a finite vocabulary.
"""

from collections import deque
from itertools import product
from math import sqrt, log
from random import Random

from .learn import advance, read, Trials


class Table:
    def __init__(self, alphabet, rows, values):
        self.alphabet = tuple(alphabet)
        self.index = {x: i for i, x in enumerate(alphabet)}
        self.moves = tuple(map(tuple, rows))
        self.values = tuple(values)
        self.contrast = False

    def run(self, word):
        state = 0
        for x in word:
            col = self.index.get(x)
            if col is not None:
                state = self.moves[state][col]
        return self.values[state]

    def pack(self, state=0):
        return (bytes((self.contrast, state, len(self.moves), len(self.alphabet)))
                + bytes(self.alphabet) + b"".join(map(bytes, self.moves))
                + bytes(x % 256 for x in self.values))

    def drop(self, k):
        """Hold the old state instead of making any cross-phase transition."""
        rows = [[v if v//k == i//k else i for v in row] for i, row in enumerate(self.moves)]
        return Table(self.alphabet, rows, self.values)


def difference(left, right):
    """Synthesize a new gain test. Reachable pairs only. Same raw events."""
    assert left.alphabet == right.alphabet
    ids = {(0, 0): 0}
    queue = deque([(0, 0)])
    rows, values = [], []
    while queue:
        i, j = queue.popleft()
        values.append(left.values[i] - right.values[j])
        moves = []
        for pair in zip(left.moves[i], right.moves[j]):
            if pair not in ids:
                ids[pair] = len(ids)
                queue.append(pair)
            moves.append(ids[pair])
        rows.append(moves)
    test = Table(left.alphabet, rows, values)
    test.contrast = True
    return test


def draw(rows, index, choices, rng):
    if rows is None:
        return [tuple(rng.choice(choices[i]) for _ in index) for i in range(len(choices))]
    moves = [list(r) for r in rows]
    for _ in range(rng.choice((1, 1, 2, 4))):
        i = rng.randrange(len(moves))
        moves[i][rng.randrange(len(index))] = rng.choice(choices[i])
    return list(map(tuple, moves))


def design(alphabet, query, rng, k, phases, proposals, screen):
    """Search using signed trial averages. Readout estimated by orthogonal contrasts."""
    n = k*phases
    if n not in (2, 4):
        raise ValueError("this pilot uses widths 2 and 4")
    signs = [tuple((-1)**((i & j).bit_count()) for j in range(n)) for i in range(n)]
    choices = [tuple(range(i//k*k, min(n, (i//k+1)*k+1))) for i in range(n)]
    best = None
    for t in range(proposals):
        parent = None if t % 3 == 0 else best[1]
        rows = draw(parent, alphabet, choices, rng)
        moments = []
        for s in signs:
            program = Table(alphabet, rows, [2*v for v in s])
            program.contrast = True
            moments.append(query(program, screen//n))
        values = [sum(m*s[j] for m, s in zip(moments, signs))/n for j in range(n)]
        estimate = sum(abs(v) for v in values)
        if best is None or estimate > best[0]:
            best = estimate, rows, tuple(1 if v > 0 else -1 for v in values)
    return Table(alphabet, best[1], best[2])


def grow(alphabet, query, seed, schedule=((2, 1), (2, 2)), total=320, screen=256,
         audit=4096, alpha=.05):
    """Search, audit an actual edit against the current machine, repeat."""
    rng = Random(12411+seed)
    current = Table(alphabet, [(0,)*len(alphabet)], [0])
    assert total % len(schedule) == 0 and screen % 4 == 0
    cutoff = sqrt(2*log(len(schedule)/alpha)/audit)
    events = []
    for k, r in schedule:
        proposed = design(alphabet, query, rng, k, r, total//len(schedule), screen)
        delta = difference(proposed, current)
        score = query(delta, audit)
        if score > cutoff:
            current = proposed
        events.append(dict(k=k, phases=r, audit=score, threshold=cutoff,
                           approved=score > cutoff, test_bytes=len(delta.pack())))
    return current, events


def run_wire(program, word):
    buf = program.pack()
    for x in word:
        buf = advance(buf, x)
    return read(buf)


def accuracy(program, jobs):
    return sum(((1-a)*y[0]+(1+a)*y[1])/2
               for w, y in jobs for a in [program.run(w)])/len(jobs)


def order_jobs():
    # One cue and a subsequent order. Each symbol alone has zero advantage.
    return [((x+2, y, 1-y), (int(x == y), int(x != y)))
            for x, y in product((0, 1), repeat=2)]


def compare(alphabet, jobs, seed, **params):
    summary = {}
    for mode, schedule in (("two", ((2, 1), (2, 1))),
                           ("grow", ((2, 1), (2, 2))),
                           ("reset", ((2, 2), (2, 2))),
                           ("flat", ((4, 1), (4, 1)))):
        sampler = Trials(jobs, seed)
        program, events = grow(alphabet, sampler.query, seed, schedule=schedule, **params)
        summary[mode] = dict(accuracy=accuracy(program, jobs),
                             no_switch=accuracy(program.drop(2), jobs) if mode in ("grow", "reset") else None,
                             samples=sampler.samples, max_test_bytes=sampler.max_bytes,
                             bytes=len(program.pack()), program=list(program.pack()), audits=events)
    return summary
