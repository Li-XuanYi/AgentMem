"""Learning readout addresses from failures on independent public scripts.

The learner sees only the (opaque) operation symbols and one response bit.
Coordinates refer to points of the script, never to its realized contents.
"""

from dataclasses import dataclass
from math import ceil, log2

NEW = -1


@dataclass(frozen=True)
class Program:
    tests: tuple
    rows: tuple
    tail: int | None

    def source(self, j, op):
        if j < len(self.rows):
            return self.rows[j][op]
        if self.tail is None:
            raise IndexError("outside the inferred finite table")
        return self.rows[-1][op] + j - len(self.rows) + 1

    def step(self, state, op, value):
        # Only nonzero values have to be materialized. The fitted tail
        # translates indices by a constant for each symbol.
        width = len(self.rows)
        if self.tail is not None:
            width = max(width, state.bit_length()+len(self.rows)-1-self.rows[-1][op])
        result = 0
        for j in range(width):
            s = self.source(j, op)
            bit = value if s == NEW else (state >> s) & 1
            result |= bit << j
        return result

    def explain(self, script):
        # Pull the final read backwards. The data are not needed.
        j = 0
        for i in reversed(range(len(script))):
            j = self.source(j, script[i])
            if j == NEW:
                return i
        return None


class Unresolved(ValueError):
    pass


class Evidence:
    """An oracle called on a public schedule and a one-coordinate test.

    A wrong prediction rules out the address. A run of hits is provisional.
    Sharing a cache reuses only the resulting address, never a value.
    """

    def __init__(self, outcome, limit, mode):
        self.call, self.limit, self.mode = outcome, limit, mode
        self.settled = {}
        self.runs = self.eliminations = self.challenges = self.jobs = 0
        self.symbols = self.max_script = 0

    def probe(self, w, i):
        self.runs += 1
        for _ in range(self.limit):
            self.jobs += 1
            self.symbols += len(w)
            self.max_script = max(self.max_script, len(w))
            if not self.call(w, i):
                self.eliminations += 1
                return False
        return True

    def address(self, w):
        if w not in self.settled:
            for i in reversed(range(len(w))):
                if self.probe(w, i):
                    self.settled[w] = i
                    break
            else:
                raise Unresolved("the label cannot be a copy of any write")
        return self.settled[w]

    def match(self, w, proposed):
        self.challenges += 1
        if w in self.settled or self.mode == "identify":
            return self.address(w) == proposed
        return self.probe(w, proposed)


def tail_start(rows, repeats):
    # Infer an index translation when every column exhibits it.
    if len(rows) < repeats:
        return None
    def delta(j):
        return tuple(k-j for k in rows[j]) if NEW not in rows[j] else None
    d = delta(len(rows)-1)
    if d is None or any(delta(i) != d for i in range(len(rows)-repeats, len(rows))):
        return None
    start = len(rows)-repeats
    while start and delta(start-1) == d:
        start -= 1
    return start


def learn(anchors, alphabet, outcome, mode="target", cap=8, repeats=3, risk=.01):
    """Read tests are suffixes, generated only when all old origins fail.

    For prefix p and pending test v, probe p + event + v. Its answer may
    come from the event or from a previously discovered read test on p.
    All anchors, including those on which current tests alias, must agree.
    """
    if mode not in ("identify", "target"):
        raise ValueError(mode)
    anchors = tuple(map(tuple, anchors))
    n = len(anchors)
    maximum = max(map(len, anchors))+cap
    runs = n*cap*(maximum+alphabet*(cap+1+maximum))
    lab = Evidence(outcome, ceil(log2(runs/risk)), mode)
    tests = [()]
    rows, history, basis = [], [], []
    retained = 0
    for j, v in enumerate(tests):
        if j >= cap:
            raise Unresolved("not enough budget to extrapolate")
        while len(basis) < len(tests):
            u = tests[len(basis)]
            a = tuple(lab.address(p+u) for p in anchors)
            if any(i >= len(p) for p, i in zip(anchors, a)):
                raise Unresolved("test has its own intervening source")
            if a in basis:
                raise Unresolved("redundant test")
            basis.append(a)
        row = []
        for op in range(alphabet):
            suffix = (op,)+v
            words = [p+suffix for p in anchors]
            # Rejected hypotheses may make exactly the same prediction on
            # an anchor. Share that receipt across all such hypotheses.
            cache = {}
            excluded = []
            for candidate in range(NEW, len(basis)):
                addrs = list(map(len, anchors)) if candidate == NEW else basis[candidate]
                for i, pos in enumerate(addrs):
                    if (i, pos) not in cache:
                        cache[i, pos] = lab.match(words[i], pos)
                    if not cache[i, pos]:
                        excluded.append((candidate, i, pos))
                        break
                else:
                    row.append(candidate)
                    break
            else:
                # Some positions cannot support a state at the chosen cut.
                # Refuse rather than create a test with its own data.
                a = tuple(lab.address(w) for w in words)
                if any(i >= len(p) for p, i in zip(anchors, a)):
                    raise Unresolved("observed dependence is not a fixed pullback")
                if a in basis:
                    raise Unresolved("inconsistent source evidence")
                row.append(len(tests))
                tests.append(suffix)
                basis.append(a)
            retained = max(retained, len(cache))
            history.append(dict(read=j, op=op, rejected=excluded, source=row[-1]))
        rows.append(tuple(row))
        start = tail_start(rows, repeats)
        if len(tests) == len(rows) or start is not None:
            program = Program(tuple(tests), tuple(rows), None if len(tests) == len(rows) else start)
            audit = dict(limit=lab.limit, max_runs=runs, jobs=lab.jobs, symbols=lab.symbols,
                         ruled_out=lab.eliminations, longest=lab.max_script,
                         probes=lab.runs, tested_equalities=lab.challenges,
                         cached_addresses=len(lab.settled), max_temporary_receipts=retained,
                         basis=basis, trace=history)
            return program, audit
    raise Unresolved("incomplete table")
