"""Data-derived signed writes and their credit probes. No access to grading metadata."""

from collections import defaultdict
from random import Random

import numpy as np

from .bench import atoms, bytesize, context, unique_terms


def dense(rows):
    terms = sorted(set().union(*rows))
    ids = {w: i for i, w in enumerate(terms)}
    x = np.zeros((len(rows), len(terms)))
    for i, row in enumerate(rows):
        x[i, [ids[w] for w in row]] = 1
    return x, terms


def ridge(x, y):
    return x.T @ np.linalg.solve(x @ x.T + 1.0 * np.eye(len(x)), y)


def fit(pairs, mode="credit"):
    rows = [x for pair in pairs for x, _ in pair]
    actions = sorted(set().union(*(x.menu for x in rows)))
    targets = np.zeros((len(rows), len(actions)))
    rng = Random(255)
    for i, pair in enumerate(pairs):
        flip = mode == "shuffle" and rng.random() < 0.5
        for j, (x, _) in enumerate(pair):
            reward = pair[j ^ int(flip)][1]
            for a, r in zip(x.menu, reward):
                targets[i*2+j, actions.index(a)] = r
    ctx, terms = dense([context(x) for x in rows])
    scale = 1 / np.maximum(1, np.linalg.norm(ctx, axis=1, keepdims=True))
    ctx_coef = ridge(ctx * scale, targets)
    prior = (ctx * scale) @ ctx_coef
    records = [unique_terms(x) for x in rows]
    if mode == "direct":
        # Direct regression using every observed term, without the paired writer.
        features, keys = dense(records)
        rules = [((w,), ()) for w in keys]
    else:
        rules = set()
        for i in range(0, len(rows), 2):
            if np.array_equal(targets[i], targets[i+1]):
                continue
            a, b = records[i], records[i+1]
            for prefix in ("a ", "o "):
                plus = tuple(sorted(v for v in a-b if v.startswith(prefix)))
                minus = tuple(sorted(v for v in b-a if v.startswith(prefix)))
                if plus or minus:
                    rules.add(max((plus, minus), (minus, plus)))
        rules = sorted(rules)
        trial = Writer(rules)
        features = np.array([trial.vector(trial.stream(x.history)) for x in rows])
    residual = targets - prior
    if mode == "direct":
        coef = ridge(features, residual)
    else:
        # The added rows are differences of outcome residuals within each terminal view.
        def augment(matrix):
            return np.vstack([matrix, matrix[0::2] - matrix[1::2]])
        coef = ridge(augment(features), augment(residual))
    return Program(rules, actions, terms, ctx_coef, coef)


class Writer:
    """Every inferred variable is a last-direction latch for a learned pair of sets."""

    def __init__(self, rules):
        self.rules = rules
        index = defaultdict(list)
        for j, sides in enumerate(rules):
            for sign, values in zip((1, -1), sides):
                for v in values:
                    index[v].append((j, sign))
        self.index = dict(index)

    def updates(self, row):
        out = {}
        for v in atoms(*row):
            for j, sign in self.index.get(v, ()):
                out[j] = sign if out.get(j, sign) == sign else 0
        return tuple(sorted((k, v) for k, v in out.items() if v))

    def start(self):
        return 0, {}

    def step(self, state, row, reset):
        count, values = self.start() if reset else state
        if row:
            count += 1
            for j, sign in row:
                values[j] = (sign, count)
        return count, values

    def stream(self, history):
        state = self.start()
        for row in history:
            state = self.step(state, self.updates(row), False)
        return state

    def vector(self, state):
        x = np.zeros(len(self.rules))
        for j, (sign, _) in state[1].items():
            x[j] = sign
        return x


class Program(Writer):
    def __init__(self, rules, actions, terms, ctx, coef):
        super().__init__(rules)
        self.actions, self.terms, self.ctx, self.coef = actions, terms, ctx, coef
        self.by_term = {v: i for i, v in enumerate(terms)}
        self.by_action = {v: i for i, v in enumerate(actions)}

    def size(self):
        return (bytesize([self.rules, self.actions, self.terms])
                + self.ctx.nbytes + self.coef.nbytes)

    def reader(self, x):
        ids = [self.by_term[w] for w in sorted(context(x)) if w in self.by_term]
        prior = self.ctx[ids].sum(axis=0) / max(1, len(ids))**0.5
        # New action names receive zero fitted utility.
        menu = [self.by_action.get(a, -1) for a in x.menu]
        base = np.append(prior, 0.0)[menu]
        contrib = np.column_stack((self.coef, np.zeros(len(self.rules))))[:, menu]
        return Reader(base, contrib)


class Reader:
    def __init__(self, base, contrib):
        self.base, self.contrib = base, contrib

    def scores(self, state):
        z = self.base.copy()
        for j, (sign, _) in sorted(state[1].items()):
            z += sign * self.contrib[j]
        return z

    def challenge(self, state, k):
        """Select the currently strongest source for the top-vs-runner-up margin."""
        scores = self.scores(state)
        top, second = np.argsort(-scores, kind="stable")[:2]
        mass = np.zeros(k)
        count, values = state
        for j, (sign, time) in sorted(values.items()):
            age = count - time
            if age < k:
                mass[age] += sign * (self.contrib[j, top] - self.contrib[j, second])
        return int(mass.argmax()) + 1 if k and mass.max() > 0 else 0
