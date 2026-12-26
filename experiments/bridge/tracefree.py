"""Two independent pair links. No three-way coin, no retained instrument bit."""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from agentmem.bridge import compile_bridge, intervals
from agentmem.join import masses
from agentmem.relay import Relations

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "relay"))
from feedback import Coupled
from lab import states


def rewards(kind, seed):
    rng = np.random.default_rng(seed)
    # Two prefix decisions select a dependency between the last two tools.
    if kind == "triangle":
        endpoints = [(0, 1), (1, 2), (2, 0), (0, 1)]
        effects = np.array([.30, -.65, .85])
    elif kind == "cycle":
        endpoints = [(0, 1), (1, 2), (2, 3), (3, 0)]
        effects = np.array([.25, -.45, .70, -.90])
    elif kind == "inert":
        endpoints, effects = [(0, 0)]*4, np.array([.8])
    else:
        raise ValueError(kind)
    rng.shuffle(endpoints)
    if rng.integers(2):
        endpoints = [edge[::-1] for edge in endpoints]
    return np.array([effects[endpoints[h][x]]*v
                     for h, x, v in product(range(4), range(2), (-1, 1))])


def observed_response(f, model, rule):
    # This function is only for evaluation. Integrate out all private tools.
    labels = states(model.writer[:2])
    value = 0.
    for h, label in enumerate(labels):
        for u, v in product((-1, 1), repeat=2):
            x, y, parent = rule.hop(label, u, v)
            assert parent == model.writer[2][label][int(x>0)]
            index = 4*h + 2*int(x>0) + int(y>0)
            value += u*v*f[index]/16
    return float(value)


def exact_budget(model):
    w = len(model.writer[3])
    needed = min(len(intervals(model, 2, 3, signs)[0][0])
                 for signs in product((-1, 1), repeat=len(model.writer[2])))
    return w, needed


def sample(f, model, rule, alpha, rng, n):
    # U and V are independent random signs. Each touches only two jobs.
    header = rng.integers(0, 4, n)
    s = states(model.writer[:2])[header]
    u, v = rng.choice([-1, 1], (2, n))
    x = np.asarray(rule.enter)[s] * u
    r = np.asarray(rule.write)[s, (x>0).astype(int)]
    env = header*4 + 2*(x>0)
    del x, s, header
    # The action interface gives B no read access to env or either coin.
    y = np.asarray(rule.exit)[r] * v
    score = f[env+(y>0)]
    del r, y, env
    def terminal(mu):
        return np.where(rng.random(n) < (1+mu)/2, 1, -1)
    payoffs = np.stack((terminal(alpha*u), terminal(score), terminal(alpha*v)))
    del u, v, score
    return payoffs.prod(axis=0)


def solve(kind, seed, count, n=128):
    f = rewards(kind, seed)
    pilot = Coupled(f, 1021+seed, count)
    try:
        # Use separated families. The known lower bound is on centered L2 distance.
        model = pilot.train(.035 if kind == "cycle" else .11, 5)
    except OverflowError:
        return dict(kind=kind, seed=seed, count=count, calls=pilot.calls, failed=True)
    w, needed = exact_budget(model)
    rng = np.random.default_rng(1808+seed)
    # Reflect the actual reward map after the pilot. The pilot law cannot tell.
    f = f * rng.choice([-1., 1.])
    # A retired program's unsigned relative product with this program is stored.
    # This prior equation is an input to the retirement example, not newly sampled.
    old = int(rng.choice((-1, 1)))
    guessed = np.array([sum(model.explain(x, 1)) for x in product((0, 1), repeat=4)])
    orient = int(np.sign(f @ guessed)) or 1
    pilot_error = float(np.max(np.abs(f - orient*guessed)))
    comparisons = []
    for spare in range(w+1):
        probe = compile_bridge(model, 2, spare)
        if count is None:
            assert (abs(probe.gain-probe.ceiling)<1e-9) == (spare >= needed)
        samples = sample(f, model, probe, .8, rng, n)
        measured = float(samples.mean())
        ledger = Relations()
        ledger.add(3, old*orient)
        # A conservative Hoeffding rule controls the sign of the measured product
        # conditional on the pilot. A wrong writer can still give wrong credit.
        if abs(measured) > np.sqrt(2*np.log(40)/n):
            ledger.add(2, 1 if measured > 0 else -1)
        decoded = ledger.read(1)
        comparisons.append(dict(spare=spare, copies=probe.split,
                                predicted=probe.gain, ceiling=probe.ceiling,
                                achieved=orient*observed_response(f, model, probe),
                                mean=measured, answer=("abstain" if decoded is None
                                      else "right" if decoded == old else "wrong")))
    return dict(kind=kind, seed=seed, count=count, failed=False, width=w,
                calls=pilot.calls, first_spare=needed, error=pilot_error,
                slots=len(model.writer[2]), rows=comparisons)


if __name__ == "__main__":
    print(json.dumps([solve(kind, s, count)
                      for kind in ("inert", "triangle", "cycle")
                      for count in (None, 8192, 131072)
                      for s in range(64)], indent=1))
