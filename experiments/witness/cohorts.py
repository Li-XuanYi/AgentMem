"""Two independent cohorts and two observationally identical old worlds.

One uniformly sampled transition and one vote per job.  The new bit on a
logged transition is its source child, if required.  No path crosses the
simulator/learner boundary.  Outcomes are simulated, not real user data.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from math import sqrt
from random import Random
import json

from .flow import Receipt, audit, compile_rule
from .frontier import route
from .repair import Repair


def patterns(world):
    # Relative signs: 1 agrees with B, -1 disagrees and 0 denotes absence.
    if world == 0:
        return [(1, 0)]*4 + [(0, 1)]*4 + [(1, 1)]*2 + [(1, -1), (-1, 1)]
    return [(1, 0)]*3 + [(0, 1)]*3 + [(-1, 0), (0, -1)] + [(1, 1)]*4


def simulate(rng, cases, repair=None):
    """A single run returns only its old/new receipt, never a path."""
    truth = rng.randrange(2)
    x, y = rng.choice(cases)
    stamp, private = rng.randrange(3), 0
    for t, edge in enumerate(route(((2*truth-1)*x, (2*truth-1)*y))):
        if t == stamp:
            observed = edge, private
        if repair:
            private, _ = repair.advance(private, edge)
    a = rng.randrange(2)
    reward = int(a == truth)
    return observed, a if reward else 1-a


def census(world, repair=None):
    """Evaluation only. Same observable laws before splitting, not same samples."""
    law = Counter()
    for b in range(2):
        for a, c in patterns(world):
            child = 0
            for e in route((a*(2*b-1), c*(2*b-1))):
                law[b, e, child] += 1
                if repair:
                    child, _ = repair.advance(child, e)
    return law


def population(world, rule):
    return F(sum(rule.decide(route((a*(2*b-1), c*(2*b-1)))) == b
                 for b in (0, 1) for a, c in patterns(world)), 24)


def run(seed=2026, jobs=16000):
    assert census(0) == census(1)
    rng = Random(seed)
    # After each trial, retain aggregate counts indexed by just one update.
    flows = defaultdict(lambda: [0, 0])
    for _ in range(jobs):
        (e, _), b = simulate(rng, patterns(0))
        flows[e][b] += 3
    cut = compile_rule(flows)
    once = compile_rule(flows, exact=True)
    fix = Repair(flows, cut)
    rows = []
    for world in (0, 1):
        draws = []
        for _ in range(jobs):
            (e, _), b = simulate(rng, patterns(world))
            draws.append(Receipt(e, 3, b))
        upper = audit(cut, draws, 3, .05)
        del draws
        total = square = entries = 0
        for _ in range(jobs):
            (e, child), b = simulate(rng, patterns(world), fix)
            _, term = fix.advance(child, e)
            # The unique emission transition contributes the signed decision.
            paid = e.u in fix.live and e.v not in fix.live
            z = (2*b-1)*(2*term-1)*3 if paid else 0
            total += z
            square += z*z
            entries += e.u in fix.split
        rows.append(dict(world=world, old_accuracy_lower95=1-upper,
                         next_accuracy=.5+total/(2*jobs),
                         next_se=.5*sqrt((square/jobs-(total/jobs)**2)/jobs),
                         true_accuracy=float(population(world, cut)),
                         one_crossing=float(population(world, once)),
                         extra_source_bits=entries))
    return dict(seed=seed, training_jobs=jobs, audits_per_world=jobs,
                new_jobs_per_world=jobs, old_identical=True,
                new_identical=census(0, fix) == census(1, fix),
                split_nodes=len(fix.split), outcomes=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
