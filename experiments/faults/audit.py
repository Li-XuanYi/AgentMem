"""One-bit coverage probes for sets of distinct payload addresses.

Signs are +/-1. Coverage here means the probability that the source belongs
to this set, not decision accuracy or the energy of a general Boolean target.
"""

from bisect import bisect
from itertools import accumulate
from math import sqrt
from random import Random
import argparse
import json
from pathlib import Path

from .worlds import Workload
from .learn import learn


def design(k):
    if k < 1:
        raise ValueError("need at least one address")
    bias, sd, last, dual = [], [], [], []
    for i in range(k):
        b = (1-bias[-1])/2 if i else 0.
        g = (1+bias[-1])/2 if i else 1.
        s = sqrt(1-b*b)
        dual.append((s-(sd[-1]/2 if i else 0))/g)
        bias.append(b)
        sd.append(s)
        last.append(g)
    scale = sum(dual)
    weights = [sd[i]*(1/last[i]-(.5/last[i+1] if i+1 < k else 0))/scale
               for i in range(k)]
    mean = [(-b if i % 2 == 0 else b) for i, b in enumerate(bias)]
    return weights, mean, sd, dual


def value(i, state, bit):
    if i == 0:
        return bit
    return (state | bit) if i % 2 else (state & bit)


class Detector:
    """The random endpoint is a public trial assignment, independent of data."""
    def __init__(self, k):
        self.k = k
        w, self.mean, self.sd, self.dual = design(k)
        self.cdf = list(accumulate(w))
        self.cdf[-1] = 1.
        self.scale = sum(self.dual)

    def plan(self, rng):
        return bisect(self.cdf, rng.random())

    def settle(self, last, bit, success):
        y = (2*bit-1)*(2*success-1)
        return self.scale*y*((2*bit-1)-self.mean[last])/self.sd[last]


def checked_moments(k):
    """All distinct first moments of time-varying binary controllers.

    Signed integer counts avoid float-based merging or tolerance pruning.
    """
    states = {(1,)}
    for depth in range(k):
        out = set()
        for b, *coeff in states:
            for op in range(16):
                x, y, z, w = (2*((op >> i) & 1)-1 for i in range(4))
                def branch(lo, hi):
                    return ((lo+hi)*(1 << depth)+(hi-lo)*b)//2
                l, r = branch(x, z), branch(y, w)
                out.add((l+r, *(a*(z+w-x-y)//2 for a in coeff), r-l))
        states = out
    return states


def verify(k):
    detector = Detector(k)
    states = checked_moments(k)
    best = max(sum(l*abs(x) for x, l in zip(c, detector.dual))/sqrt(4**k-b*b)
               for b, *c in states if abs(b) < (1 << k))
    return dict(k=k, count=len(states), dual_ratio=round(best, 12),
                second=round(detector.scale**2, 8), single=k*k)


def trial(k, missing, n, seed):
    # Three instruments on identically distributed, independently drawn
    # tasks. The source law is deliberately nonuniform. No observed choice.
    detector = Detector(k)
    info = {}
    for mode in ("prefix", "sample", "last"):
        x, plan, owner = (Random(seed+v) for v in (1, 2, 3))
        total = second = 0.
        for _ in range(n):
            if mode == "prefix":
                stop = detector.plan(plan)
            else:
                stop = plan.randrange(k) if mode == "sample" else k-1
            j = k if owner.random() < missing else int(k*owner.random()**3)
            state = 0
            for i in range(k+1):
                bit = x.getrandbits(1)
                if i == j:
                    truth = bit
                if i <= stop:
                    state = value(i, state, bit) if mode == "prefix" else bit
            ok = int(state == truth)
            score = detector.settle(stop, state, ok) if mode == "prefix" else k*(2*ok-1)
            total += score
            second += score*score
        info[mode] = (round(total/n, 6), round(second/n, 6))
        seed += 10
    return dict(k=k, missing=missing, jobs_per_arm=n, estimates=info)


def sqlite_audit(seed, n):
    """A learned machine defines the addresses to monitor, before the suffix.

    During the audit no receipt carries the suffix choice to the observer.
    The simulator chooses from *all* the levels after the monitored writes.
    """
    env = Workload("sql", seed)
    model, fit = learn(env.anchors(), 5, env.lab)
    k = 6
    detector = Detector(k)
    pre = env.mask([0]+[1, 0]*9)
    prior = env.executed
    # Repeated tests are obtained by following the extrapolated table.
    def path(j):
        if j < len(model.tests):
            return model.tests[j]
        if model.tests[-1][1:] != model.tests[-2]:
            raise ValueError("non-repeating witness")
        return (model.tests[-1][0],)*(j-len(model.tests)+1)+model.tests[-1]
    positions = sorted({model.explain(pre+path(j)) for j in range(k)})
    if len(positions) != k or max(positions) >= len(pre):
        raise ValueError("audit must target distinct prior payloads")
    total = second = 0.
    plan, owner = Random(seed+13), Random(seed+20)
    for _ in range(n):
        state, stop = 0, detector.plan(plan)
        with env.execute() as (send, finish):
            for t, op in enumerate(pre):
                bit = env.rng.getrandbits(1)
                send(op, bit)
                if t in positions:
                    i = positions.index(t)
                    if i <= stop:
                        state = value(i, state, bit)
            j = owner.randrange(10)
            if j:
                for op in env.mask([3]*(j-1)+[2]):
                    send(op, env.rng.getrandbits(1))
            ok = int(state == finish())
        score = detector.settle(stop, state, ok)
        total += score
        second += score*score
    return dict(k=k, seed=seed, fit_jobs=fit["jobs"], positions=positions, expected=.6,
                coverage=round(total/n, 6), observed_second=round(second/n, 6),
                predicted_second=round(detector.scale**2, 6), jobs=n, actions=env.executed-prior)


def study():
    return dict(checks=[verify(k) for k in range(1, 8)],
                simulated=[trial(k, .4, 80000, 31000+k) for k in (3, 8, 24)],
                sqlite=sqlite_audit(31000, 10000),
                cost={k: round(Detector(k).scale**2, 6) for k in (8, 16, 32, 64, 128, 1024)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), sort_keys=True, indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
