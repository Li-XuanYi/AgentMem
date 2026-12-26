"""A closed loop with only pair sources. No provided equations or signs."""
import json
from math import log, sqrt
from pathlib import Path
import sys

import numpy as np

from tracefree import observed_response, rewards, sample
from agentmem.bridge import compile_bridge
from agentmem.relay import Relations
from feedback import Coupled
from lab import contact, reconstruction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "join"))
from sql_workload import table


def signed(value, n):
    # Conditional on the model, each of the two estimates is a mean of
    # independent bounded variables. For the difference use a bound for n.
    return int(np.sign(value)) if abs(value) > sqrt(2*log(80)/n) else None


def retire(old, kind, seed, n, pilots):
    rng = np.random.default_rng(229+seed)
    # The mean SQL outcome is centered and scaled. Unknown polarity is
    # randomized BEFORE the pilots. No table is passed to a learner.
    old = old * rng.choice((-1, 1))
    active = rewards(kind, 2407+seed)*rng.choice((-1, 1))
    prior = Coupled(old, 57+seed, pilots)
    current = Coupled(active, 153+seed, pilots)
    # The leaves are independent copies of an unrelated, single-decision
    # unsolved task. Their common unknown orientation cancels.
    leaf = .8*rng.choice((-1, 1))
    row = dict(kind=kind, seed=seed, trials=n, pilot=pilots)
    try:
        previous = prior.train(.08, 8)
        local = current.train(.11, 5)
    except OverflowError:
        return dict(row, failed=True, jobs=4*pilots*(prior.calls+current.calls))
    original = (old, previous.compile()[0])
    now = (active, local.compile()[0])
    score = contact([original, now], n, rng)
    raw = signed(score, n)
    del original, now
    # No additional call to the old service is made. Its table survives only
    # in the external verifier below. The learner holds the equation and writer.
    cases = []
    for budget in [0, 1]:
        store = Relations()
        if raw is not None:
            store.add(3, raw)
        assert store.read(1) is None
        plan = compile_bridge(local, 2, budget)
        z = sample(active, local, plan, leaf,
                   np.random.default_rng(seed+9088), n)
        direction = signed(z.mean(), n)
        if direction is not None:
            store.add(2, direction)
        solution = store.read(1)
        err = reconstruction(old, previous, solution)
        estimated = np.array([sum(previous.explain(
            tuple(map(int, format(h, "07b"))), 1)) for h in range(len(old))])
        correct = int(np.sign(old @ estimated))
        cases.append(dict(answer="abstain" if solution is None else
                          "right" if solution == correct else "wrong",
                          max_error=err, retained=len(plan.project),
                          signal=observed_response(active, local, plan),
                          extra=budget, estimates=plan.gain))
    return dict(row, failed=False, jobs=4*pilots*(prior.calls+current.calls)+7*n,
                cases=cases)


if __name__ == "__main__":
    # Unchanged underlying SQL truth table, sampled signs and receipt noise.
    f = np.asarray(list(table().values()), float).ravel()
    old = .6*(f-f.mean())
    print(json.dumps([retire(old, kind, seed, n, pilot)
                      for kind in ("inert", "triangle")
                      for n, pilot in [(256, 65536), (2048, 4194304)]
                      for seed in range(32)], indent=1))
