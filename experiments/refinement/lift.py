"""Build a credit estimator inside the spare states of a frozen controller.

Every private row projects to the old transition row. No hidden per-run
coin, history, original treatment or auxiliary path flag may persist.
"""

from dataclasses import dataclass
from fractions import Fraction as F


def multiply(row, matrix):
    return tuple(sum(a*b for a, b in zip(row, col)) for col in zip(*matrix))


def kernel(size, stay):
    if not 0 < stay < 1 or size < 2:
        raise ValueError("need a positive stochastic kernel")
    return tuple(tuple(stay if i == j else (1-stay)/(size-1)
                       for j in range(size)) for i in range(size))


def factor(table):
    """Exact rank decomposition using independent original columns."""
    rows, cols = len(table), len(table[0])
    work = [list(map(F, r)) for r in table]
    pivots = []
    for j in range(cols):
        i = len(pivots)
        k = next((k for k in range(i, rows) if work[k][j]), None)
        if k is None:
            continue
        work[i], work[k] = work[k], work[i]
        work[i] = [x/work[i][j] for x in work[i]]
        for k in range(rows):
            if k != i:
                work[k] = [x-work[k][j]*v for x, v in zip(work[k], work[i])]
        pivots.append(j)
    return [[F(row[j]) for j in pivots] for row in table], work[:len(pivots)]


def decompose(values):
    """Successive cuts of a binary-word function. No state labels."""
    if len(values) < 2 or len(values) & (len(values)-1) or not any(values):
        raise ValueError("nonzero complete binary table required")
    rest = [values]
    cores = []
    while len(rest[0]) > 1:
        n = len(rest[0]) // 2
        rows = [row[j*n:(j+1)*n] for row in rest for j in (0, 1)]
        left, rest = factor(rows)
        cores.append((left[::2], left[1::2]))
    return cores, tuple(row[0] for row in rest)


def private(maps):
    """Embed one pair of signed maps into stochastic rows on one old state.

    Axis i is e_i - e_last. The reference row is uniform. Gains are public
    and depend only on the learned maps, never on a realized input word.
    """
    n = len(maps[0][0]) + 1
    centered = []
    for m in maps:
        rows = [tuple(row) + (-sum(row),) for row in m] + [(F(0),)*n]
        center = tuple(sum(col)/len(rows) for col in zip(*rows))
        centered.append([tuple(x-y for x, y in zip(row, center)) for row in rows])
    radius = max(-x for mat in centered for row in mat for x in row)
    scale = min(F(1), F(1, n) / radius) if radius else F(1)
    mean = (F(1, n),) * n
    return scale, tuple(tuple(tuple(z + scale*x for z, x in zip(mean, row))
                              for row in mat) for mat in centered)


def lifted(old, src, dst, hidden):
    """Split only src and dst. All hidden rows have their prescribed marginal."""
    n = len(old)
    before = [(i, k) for i in range(n)
              for k in range(len(hidden) if i == src else 1)]
    width = len(hidden[0])
    rows = []
    for i, inside in before:
        weights = hidden[inside] if i == src else (F(1, width),)*width
        row = []
        for j in range(n):
            if j == dst:
                row.extend(old[i][j] * w for w in weights)
            else:
                row.append(old[i][j])
        rows.append(tuple(row))
    return tuple(rows)


@dataclass
class Lift:
    ranks: tuple
    steps: tuple
    decoder: tuple

    def distribution(self, a, word):
        row = tuple(F(i == (0 if a == 1 else 1)) for i in range(len(self.steps[0][0])))
        for step, x in zip(self.steps, word, strict=True):
            row = multiply(row, step[x])
        return row

    def average(self, word):
        values = []
        for a in (1, -1):
            row = self.distribution(a, word)
            values.append(sum(x*y for x, y in zip(row, self.decoder)))
        return (values[0] - values[1]) / 2


def compile_effect(values, old):
    """Exact conditional signed score, centered under a fair assignment."""
    cores, tail = decompose(values)
    ranks, steps, gain = [1], [], F(1)
    for pair in cores:
        scale, hidden = private(pair)
        gain *= scale * old[0][0]
        steps.append(tuple(lifted(old, 0, 0, mat) for mat in hidden))
        ranks.append(len(pair[0][0]))
    decoder = (tail[0]/gain, -tail[0]/gain) + (F(0),)*(len(old)-1)
    return Lift(tuple(ranks), tuple(steps), decoder)


@dataclass
class Plan:
    path: tuple
    gain: object
    pool: object
    terminal: object
    moment: object
    last: int

    def score(self):
        # + and - on the final split, zero elsewhere
        fraction = self.pool / (2*self.terminal)
        return 2*(1-fraction)/self.gain, -2*fraction/self.gain

    def run(self, chain, flips, word, a):
        """Forward distribution of the optimal one-extra-state policy."""
        q = [int(i == 0) for i in range(len(chain[0]))]
        z = int(a == 1)
        for t, (mat, j) in enumerate(zip(chain, self.path[1:], strict=True), 1):
            i = self.path[t-1]
            p = mat[i][j]
            new = multiply(q, mat)
            if flips[t-1] and word[t-1]:
                z = q[i]-z
            # Before the last possible toggle, re-enter on a fair coin.
            # Starting with that toggle all re-entries go to the minus child.
            z = z*p + ((new[j]-q[i]*p)/2 if t < self.last else 0)
            q = new
        plus, minus = self.score()
        neg = self.terminal - z
        return plus*z + minus*neg, plus*plus*z + minus*minus*neg


def plan(chain, last):
    """Optimize the split schedule with a max-product DP, start at state 0."""
    if not 1 <= last <= len(chain):
        raise ValueError("last must be in 1..T, use 1 for constant signs")
    n = len(chain[0])
    q = [int(i == 0) for i in range(n)]
    prefix = {0: (1, (0,))}
    for mat in chain[:last-1]:
        q = multiply(q, mat)
        prefix = {j: max((v*mat[i][j], route + (j,)) for i, (v, route) in prefix.items())
                  for j in range(n)}
    split = q
    for mat in chain[last-1:]:
        q = multiply(q, mat)
    choices = []
    for i, (u, route) in prefix.items():
        suffix = {i: (1, ())}
        for mat in chain[last-1:]:
            suffix = {j: max((v*mat[a][j], path + (j,)) for a, (v, path) in suffix.items())
                      for j in range(n)}
        for j, (v, path) in suffix.items():
            gain, pool = u*v, split[i]*v
            if gain:
                moment = pool*(2-pool/q[j])/(gain*gain)
                choices.append(Plan(route+path, gain, pool, q[j], moment, last))
    if not choices:
        raise ValueError("no surviving path")
    return min(choices, key=lambda item: item.moment)
