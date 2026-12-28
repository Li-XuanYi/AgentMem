"""Select trials before the observation is known, then a final action conditional on it."""
from dataclasses import dataclass, field
from math import log, sqrt
from random import Random


ACTIONS = range(4)
PATHS = range(16)
METHODS = ("r2", "kg", "local", "ucb", "ts", "variance", "balanced", "empty", "lagged")


def information_gain(m, c, n, kg=False):
    """Expected option gain at switch price c. The KG endpoints are posterior means."""
    if kg:
        lo = m * n / (n + 1)
        hi = (m * n + 1) / (n + 1)
    else:
        radius = 2 * sqrt(m * (1 - m) / (n + 1))
        lo, hi = max(0., m - radius), min(1., m + radius)
    if not lo < c < hi:
        return 0.
    return (m - lo) / (hi - lo) * (hi - c) - max(m - c, 0.)


@dataclass
class Cell:
    n: int = 0
    hits: int = 0
    costs: float = 0.

    def mean(self):
        return (self.hits + 1) / (self.n + 2)

    def add(self, last, total):
        self.n += 1
        self.hits += int(last)
        self.costs += total - last


@dataclass
class Table:
    count: int = 0
    inactive: float = 0.
    previous: tuple = ()
    data: dict = field(default_factory=dict)

    def record(self, key, action, last, total):
        self.count += 1
        if action is None:
            self.inactive += total
            return
        self.data.setdefault(key, [Cell() for _ in ACTIONS])[action].add(last, total)

    def rows(self):
        for key, cells in self.data.items():
            n = sum(c.n for c in cells)
            avg = sum(c.costs for c in cells) / n
            values = [c.mean() + (c.costs / c.n if c.n else avg) for c in cells]
            yield key, cells, n / self.count, values

    def value(self):
        return self.inactive / self.count + sum(w * max(q) for _, _, w, q in self.rows())

    def policy(self):
        choices, marginal = {}, [0.] * 4
        for key, _, w, q in self.rows():
            choices[key] = max(ACTIONS, key=q.__getitem__)
            for a in ACTIONS:
                marginal[a] += w * q[a]
        return choices, max(ACTIONS, key=marginal.__getitem__)


def trial(row, competitor, method, rng):
    """All acquisition rules share cells, cost estimates, and deployment code."""
    if method == "balanced":
        return -row.count, {}
    value = row.value()
    score, moves = 0., {}
    for key, cells, w, q in row.rows():
        estimates = []
        for a, cell in enumerate(cells):
            m, n = cell.mean(), cell.n + 2
            if method == "ucb":
                u = (cell.hits / cell.n + sqrt(2 * log(max(2, w * row.count)) / cell.n)
                     if cell.n else float("inf"))
                est = q[a] - m + u
            elif method == "ts":
                est = q[a] - m + rng.betavariate(cell.hits + 1, cell.n - cell.hits + 1)
            elif method == "variance":
                est = m * (1 - m) / (n + 1)
            else:
                threshold = max(q[b] for b in ACTIONS if b != a)
                if method != "local":
                    threshold = max(threshold, max(q) + (competitor - value) / w)
                est = information_gain(m, threshold - (q[a] - m), n, method == "kg")
            estimates.append(est)
        best = max(ACTIONS, key=lambda a: (estimates[a], -cells[a].n, -a))
        moves[key] = best
        score += w * estimates[best]
    return score, moves


class Learner:
    def __init__(self, method, seed):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.tables = [Table() for _ in PATHS]
        self.rng = Random(seed)
        self.active = []
        self.count = 0

    def choose(self):
        if self.count < len(PATHS):
            return self.count, {}
        paths = self.active or PATHS
        if self.count % 8 == 0:
            return min(paths, key=lambda i: self.tables[i].count), {}
        values = {i: self.tables[i].value() for i in paths}
        def assess(i):
            other = max((v for j, v in values.items() if i != j), default=-float("inf"))
            score, acts = trial(self.tables[i], other, self.method, self.rng)
            return score, -self.tables[i].count, -i, acts
        _, _, idx, moves = max(assess(i) for i in paths)
        return -idx, moves

    def key(self, symbols):
        return () if self.method == "empty" else symbols

    def decision(self, p, moves, symbols):
        key = self.key(symbols)
        if key in moves:
            return moves[key]
        cells = self.tables[p].data.get(key)
        return min(ACTIONS, key=lambda a: cells[a].n) if cells else 0

    def update(self, p, symbols, a, last, total):
        table = self.tables[p]
        if a is not None and p not in self.active:
            self.active.append(p)
        key = self.key(symbols)
        if self.method == "lagged":
            key, table.previous = table.previous or key, key
        table.record(key, a, last, total)
        self.count += 1

    def deploy(self):
        p = max(PATHS, key=lambda i: self.tables[i].value())
        choices, fallback = self.tables[p].policy()
        # Quotient by the learned action. Values have no identity beyond this partition.
        classes = {}
        for key, action in choices.items():
            classes.setdefault(action, []).append(key)
        return p, classes, fallback


class Signature:
    """Bounded streaming features. No time counter or environment state is available."""
    def __init__(self, first):
        self.first = self.current = first
        self.changed = self.prior = None
        self.stable = False

    def transition(self, symbol):
        if symbol == self.current:
            self.stable = True
            return None
        if self.stable:
            return self.first, self.changed, self.prior, self.current
        if self.changed is None:
            self.changed = symbol
        self.prior, self.current = self.current, symbol
        self.stable = False
        return None
