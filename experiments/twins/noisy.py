"""Known-rate independent receipt noise. Only actual delayed rewards are flipped."""

from collections import Counter
from itertools import product
from math import log
from pathlib import Path
import argparse
import json
from random import Random

from .arity import two
from .cancel import discover
from .pulses import hidden
from .trial import fresh


class NoisyTrials:
    def __init__(self, env, rng, p):
        self.env, self.rng, self.p = env, rng, p
        self.trials = Counter()
        self.events = 0

    def one(self, groups, schedule):
        n = len(schedule[0][0])
        self.trials[n] += 1
        self.events += 128*n+sum(i is not None for t in schedule for i in t[0])
        env, rng = self.env, self.rng
        states = [env.initial]*n
        for _ in range(128):
            a = rng.randrange(env.k)
            for i in range(n):
                states[i] = env.transitions[states[i]][a]
        for tick in schedule:
            for i, j in enumerate(rng.choice(tick)):
                if j is not None:
                    e = rng.choice(groups[j])
                    states[i] = env.transitions[states[i]][e]
        q = rng.randrange(env.q)
        return tuple(env.answers[s][q] ^ int(rng.random() < self.p) for s in states)


class Judge:
    def __init__(self, sample, rate):
        self.sample, self.p = sample, rate

    @staticmethod
    def decide(observe, low, high, error):
        if not 0 < low < high < 1:
            raise ValueError("invalid alternative")
        gain = log(high/low)
        loss = log((1-high)/(1-low))
        boundary = -log(error)
        ratio = 0.
        for _ in range(100000):
            ratio += gain if observe() else loss
            if abs(ratio) >= boundary:
                return ratio > 0
        raise ValueError("insufficient evidence")

    def pair(self, groups, schedule, gap, error):
        baseline = 2*self.p*(1-self.p)
        def conflict():
            a, b = self.sample(groups, schedule)
            return a != b
        return self.decide(conflict, baseline, baseline+(1-2*self.p)**2*gap, error)

    def anchor(self, groups, schedule, error):
        m = len(groups)
        p, v = self.p, 1-2*self.p
        if m == 2:
            # The ideal bits are uniform over even or odd parity vectors.
            low = (1-v**4)/16
            gap = v**4/8
        else:
            # The two longer arms both hit with probability 1/m^2: the
            # selected permutation has exactly one fixed point.
            low = p**3+3*p*p*v/m+3*p*v*v/(m*m)
            gap = v**3/(m*m)
        return self.decide(lambda: all(self.sample(groups, schedule)), low, low+gap, error)


def run(name, seed, p=.02):
    rng = Random(seed+99000)
    env = two(seed) if name == "binary" else hidden(name, seed)
    laboratory = NoisyTrials(env, rng, p)
    judge = Judge(laboratory.one, p)
    [(z, t)], lookup, info = discover(env.k, None, risk=.009, judge=judge)
    order = [z]+[i for i in range(len(t)) if i != z]
    rows = tuple(tuple(order.index(t[s][e]) for e in lookup) for s in order)
    votes = {(i, j): [] for i, j in product(range(len(t)), range(2))}
    for calls, (s, q, a, success) in enumerate(fresh(env, rows, seed+3000, 10000, 128), 1):
        reward = success ^ int(rng.random() < p)
        if len(votes[s, q]) < 13:
            votes[s, q].append(a ^ (1-reward))
        if all(len(v) == 13 for v in votes.values()):
            break
    else:
        raise ValueError("calibration incomplete")
    predicted = {cell: int(sum(values) >= 7) for cell, values in votes.items()}
    pairs = [(0, env.initial)]
    for a, b in pairs:
        for j in range(env.k):
            nxt = rows[a][j], env.transitions[b][j]
            if nxt not in pairs:
                pairs.append(nxt)
    correct = all(predicted[x, i] == env.answers[y][i] for x, y in pairs for i in (0, 1))
    return dict(kind=name, seed=seed, p=p, correct=correct, trials=dict(laboratory.trials),
                tasks=sum(i*n for i, n in laboratory.trials.items()), events=laboratory.events,
                calibration=calls, calibration_events=calls*128, rejected=info["negative"])


def study():
    return [run(kind, 29900+i) for kind in ("binary", "cycle", "permutations") for i in range(4)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf-8")
    print(report, end="")
