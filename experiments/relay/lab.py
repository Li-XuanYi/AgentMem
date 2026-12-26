"""Finite-lab experiment for outcome-only ports. Learner receives moments only."""
from itertools import product
from math import log2

import numpy as np

from agentmem.join import masses
from agentmem.relay import Relations, learn


def channel(n, seed, amplitude=.8):
    """A hidden scheduler. A header chooses the only relevant later decision."""
    k = int(log2(n))
    assert 2**k == n
    rng = np.random.default_rng(seed)
    schedule = rng.permutation(n)
    direction = rng.choice([-1., 1.], size=n)
    payload = np.arange(2**n)
    return np.concatenate([amplitude * direction[i] * (2*((payload >> (n-1-j)) & 1)-1)
                           for i, j in enumerate(schedule)])


def states(writer):
    labels = np.zeros(1, int)
    for layer in writer:
        labels = np.asarray(layer)[labels].ravel()
    return labels


def strength(response, port):
    """Exact signed correlation with a fresh coin inserted at a predictable time."""
    f = np.asarray(response)
    labels = np.zeros(1, int)
    live = np.ones(1, bool)
    total = 0.
    for layer, arm in zip(port.writer, port.signs, strict=True):
        sign = np.asarray(arm)[labels]
        means = f.reshape(len(labels), 2, -1).mean(2)
        total += np.mean(live * sign * (means[:, 1]-means[:, 0])/2)
        live = np.repeat(live & (sign == 0), 2)
        labels = np.asarray(layer)[labels].ravel()
    return float(total)


class Pilot:
    """Batched simulator. Draw the exact binomial law of output products.

    The simulator enumerates the two environments to integrate out words.
    It never gives the learner latent states, words, port times, action marks,
    match flags or per-trial seeds. A draw in moment() costs two fresh pairs
    (positive and control regimes). When count is None it returns exact means.
    """
    def __init__(self, response, seed, count):
        self.f = np.asarray(response)
        self.rng = np.random.default_rng(seed)
        self.count = count
        self.calls = 0
        self.cache = {}

    def moment(self, average):
        if self.count is None:
            return average
        p = float(np.clip((1+average)/2, 0., 1.))
        return 2*self.rng.binomial(self.count, p)/self.count-1

    def covariance(self, program, i, j):
        if program not in self.cache:
            # Independent prefixes. On the event (i,j) use a common future
            # in the first regime, independent futures in the control regime.
            labels = states(program)
            f = self.f.reshape(len(labels), -1)
            values = np.array([f[labels == k].mean(0) for k in range(max(labels)+1)])
            centered = values - values.mean(1, keepdims=True)
            self.cache[program] = centered @ centered.T / f.shape[1]
        p = masses(program)
        mass = p[i]*p[j]
        base = float(self.f.mean()**2)
        self.calls += 1
        return (self.moment(base + mass*self.cache[program][i, j])
                - self.moment(base)) / mass

    def product(self, left, right):
        # Two independent local stops. Couple with correlation +1 vs -1.
        s = strength(self.f, left) * strength(self.f, right)
        base = float(self.f.mean()**2)
        self.calls += 1
        return (self.moment(base+s)-self.moment(base-s))/2

    def train(self, gap, capacity):
        return learn(int(log2(len(self.f))), self.covariance, self.product,
                     gap=gap, capacity=capacity)


def execute(response, port, coin, rng):
    """Realize an entire stream from fresh bits. No action survives the call."""
    size = len(coin)
    state = np.zeros(size, int)
    live = np.ones(size, bool)
    env = np.zeros(size, int)
    for layer, signs in zip(port.writer, port.signs, strict=True):
        sign = np.asarray(signs)[state]
        word = np.where(live & (sign != 0), (1 + coin*sign)//2,
                        rng.integers(2, size=size))
        live &= sign == 0
        state = np.asarray(layer)[state, word]
        env = 2*env + word
    return np.where(rng.random(size) < (1+response[env])/2, 1, -1)


def contact(jobs, count, rng):
    """Only the terminal signs of fresh jobs are multiplied. Public regimes alternate."""
    sums = []
    for regime in (1, -1):
        coins = rng.choice([-1, 1], (len(jobs)-1, count))
        last = regime * coins.prod(axis=0)
        # Independent local simulators have no access to other jobs.
        rewards = [execute(f, port, coin, rng)
                   for (f, port), coin in zip(jobs, [*coins, last], strict=True)]
        del coins, last
        sums.append(float(np.prod(rewards, axis=0).mean()))
    return (sums[0]-sums[1])/2


def reconstruction(f, concept, sign):
    if sign is None:
        return None
    size = len(concept.writer)
    delta = [sum(concept.explain(word, sign)) for word in product((0, 1), repeat=size)]
    return float(np.max(abs(f - f.mean() - delta)))


def run(n, seed, samples, pilot_count):
    # Two old versions disappear before the only three-way contact.
    jobs = []
    stats = []
    for i in range(5):
        f = channel(n, 813+5*seed+i)
        pilot = Pilot(f, 73+seed*11+i, pilot_count)
        try:
            concept = pilot.train(.60, n+2)
        except OverflowError:
            return dict(n=n, seed=seed, pilot_count=pilot_count, overflow=True)
        port, estimate = concept.compile()
        jobs.append((f, port))
        stats.append((concept, pilot.calls, estimate, strength(f, port)))
    ledger = Relations()
    rng = np.random.default_rng(51+seed)
    observations = []
    for ids in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 3, 4)]:
        score = contact([jobs[j] for j in ids], samples, rng)
        mask = sum(1 << j for j in ids)
        if score:
            ledger.add(mask, int(np.sign(score)))
        observations.append(dict(group=ids, score=score,
                                 resolved=[ledger.read(1<<j) for j in range(5)]))
    err = [reconstruction(f, row[0], ledger.read(1<<i))
           for i, ((f, _), row) in enumerate(zip(jobs, stats, strict=True))]
    return dict(n=n, seed=seed, pilot_count=pilot_count, overflow=False,
                pilot_queries=sum(r[1] for r in stats),
                pilot_jobs=4*sum(r[1] for r in stats)*pilot_count if pilot_count else None,
                bridge_jobs=22*samples, contacts=observations, error=err,
                strength=[r[-1] for r in stats],
                recovered=all(e is not None and e < .15 for e in err))


if __name__ == "__main__":
    import json
    print(json.dumps([run(n, seed, 128, count)
                      for n, count in [(4, None), (8, None), (4, 32768), (4, 524288)]
                      for seed in range(16)], indent=1))
