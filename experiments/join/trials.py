"""Paired, streaming, single-use simulator and exact evaluation.

All tool coins are drawn online. The environment's own state is separate
from the learned writer. The learner gets only aggregate contrasts.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from agentmem.join import fit, masses


@dataclass
class Task:
    layers: tuple
    # Last two columns give mean signed reward for action -1 and +1.
    rewards: np.ndarray
    name: str

    def __post_init__(self):
        self.layers = tuple(np.asarray(x, dtype=int) for x in self.layers)
        self.rewards = np.asarray(self.rewards, dtype=float)
        if np.max(np.abs(self.rewards)) > 1:
            raise ValueError("reward means must be in [-1,1]")


def forked(d, seed, phase=1, amplitude=.8):
    """Width-four stress case. Neither masks nor phase go to the learner."""
    rng = np.random.default_rng(seed)
    flags = rng.integers(0, 2, size=(d, 2))
    layers = [[[0, 2]]]
    for s, t in flags:
        layers.append([[i, i ^ (s if i < 2 else t)] for i in range(4)])
    g = amplitude * np.array([1, -1, phase, -phase])
    return Task(tuple(layers), np.column_stack((-g, g)), "forked")


def permutations(d, seed):
    """Noncommuting branch updates with many-to-one terminal readout."""
    rng = np.random.default_rng(seed)
    layers = [[[0, 1]], [[0, 1], [2, 3]]]
    for _ in range(d - 2):
        layers.append(np.array([rng.permutation(4), rng.permutation(4)]).T)
    g = np.array([1., 1., -1., -1.])
    return Task(tuple(layers), np.column_stack((-g, g)), "permutations")


def from_table(table, name):
    """Environment replay of a finite deterministic tool, for batched trials."""
    n = len(next(iter(table)))
    layers = [np.arange(2**(i+1)).reshape(-1, 2) for i in range(n)]
    return Task(tuple(layers), [table[x] for x in product((0, 1), repeat=n)], name)


def audit(task, model=None):
    """Only the evaluator computes exact residual classes and rollout value."""
    g = (task.rewards[:, 1] - task.rewards[:, 0]) / 2
    dist = (g[:, None] - g[None, :])**2
    gaps, widths = [], []
    reach = [np.array([0])]
    for layer in task.layers:
        reach.append(np.unique(layer[reach[-1]]))
    for i in reversed(range(len(task.layers))):
        sub = dist[np.ix_(reach[i+1], reach[i+1])]
        widths.append(len(np.unique(sub, axis=0)))
        if (sub > 0).any():
            gaps.append(float(sub[sub > 0].min()))
        a, b = task.layers[i].T
        dist = (dist[np.ix_(a, a)] + dist[np.ix_(b, b)]) / 2
    result = {"min_gap": min(gaps, default=None), "true_widths": widths[::-1]}
    if model is None:
        return result
    prob = {(0, 0): 1.}
    exact = True
    for env, learned in zip(task.layers, model.layers, strict=True):
        new = {}
        for (x, y), p in prob.items():
            for bit in (0, 1):
                key = int(env[x, bit]), learned[y][bit]
                new[key] = new.get(key, 0.) + p / 2
        prob = new
    ret, best = 0., 0.
    for (x, y), p in prob.items():
        arm = int(model.effects[y] >= 0)
        ret += p * (task.rewards[x, arm]+1) / 2
        best += p * (max(task.rewards[x])+1) / 2
        exact &= bool(task.rewards[x, arm] == max(task.rewards[x]))
    result.update(success=float(ret), oracle=float(best), optimal=exact,
                  widths=[max(map(max, layer))+1 for layer in model.layers])
    return result


class Lab:
    """Each call draws fresh pairs. No history, class tags or rewards cross calls."""

    def __init__(self, task, seed, pairs, *, mode="route", skip_delay=0):
        self.task = task
        self.rng = np.random.default_rng(seed)
        self.pairs = pairs
        self.mode = mode
        self.skip_delay = skip_delay
        self.queries = self.total = self.used = 0
        self.ratios = []
        self.peak = 0

    def coins(self, n):
        return self.rng.integers(2, size=n, dtype=np.int8)

    def settle(self, x, a):
        # A fresh, independent draw even when the histories coincide.
        mu = self.task.rewards[x, a]
        return 2 * (self.rng.random(len(x)) < (1+mu)/2).astype(int) - 1

    def distance(self, test):
        n = self.pairs
        p = masses(test.prefix)
        i, j = test.left, test.right
        m, independent = min(p[i], p[j]), p[i] * p[j]
        cross = independent if self.mode == "independent-prefix" else test.off_mass
        self.ratios.append(test.off_mass / independent)
        self.queries += 1
        self.total += n
        self.peak = max(self.peak, len(p))
        route = self.rng.random(n) < m / (m + cross)
        x = y = u = v = np.zeros(n, dtype=int)
        for level, (layer, flips) in enumerate(zip(test.prefix, test.route, strict=True)):
            a = self.coins(n)
            toggle = (self.coins(n) if self.mode == "independent-prefix"
                      else np.asarray(flips)[u, v])
            b = a ^ (toggle & route)
            x, y = self.task.layers[level][x, a], self.task.layers[level][y, b]
            u, v = np.asarray(layer)[u, a], np.asarray(layer)[v, b]
        off = ((u == i) & (v == j)) | ((u == j) & (v == i))
        keep = self.rng.random(n)
        diag = ((u == i) & (keep < m/p[i])) | ((u == j) & (keep < m/p[j]))
        hit = np.where(route, off, diag)
        polarity = self.coins(n)
        relation = route ^ polarity.astype(bool)
        del u, v, route, off, diag, keep
        # Once the cut is passed only two control bits and a hit flag matter.
        for layer in self.task.layers[len(test.prefix):]:
            a = self.coins(n)
            b = self.coins(n) if self.mode == "independent-tail" else a
            x, y = layer[x, a], layer[y, b]
        a = self.coins(n)
        b = a ^ relation
        first, second = self.settle(x, a), self.settle(y, b)
        # Shuffle receipt order together. No state or prefix accompanies it.
        if self.skip_delay:
            order = self.rng.permutation(n)
            first, second = first[order], second[order]
            polarity, hit = polarity[order], hit[order]
        signed = first * second * (1 - 2*polarity)
        self.used += int(hit.sum())
        if self.mode == "untagged":
            # Same bound without a hit flag. Misses get independent sign noise.
            return float(np.where(hit, signed, 1-2*self.coins(n)).mean() /
                         (m*cross/(m+cross)))
        if not hit.any():
            raise OverflowError("no usable pair")
        return float(4 * signed[hit].mean())

    def calibrate(self, writer, target):
        # An action of the second job is a fair coin independent of both paths.
        n = self.pairs
        self.total += n
        x = y = u = np.zeros(n, dtype=int)
        for env, layer in zip(self.task.layers, writer, strict=True):
            a, b = self.coins(n), self.coins(n)
            x, y, u = env[x, a], env[y, b], np.asarray(layer)[u, a]
        second = self.coins(n)
        first = np.where(u == target, second, self.coins(n))
        result = self.settle(x, first) * (2*second-1)
        self.settle(y, second)
        return float(result.mean() / masses(writer)[target])

    def learn(self, gap, cap):
        return fit(len(self.task.layers), self.distance, self.calibrate,
                   gap=gap, max_states=cap)
