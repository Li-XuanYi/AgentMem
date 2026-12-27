"""Turn residual symmetries into just enough concurrent terminal trials."""

from math import ceil, log
from pathlib import Path
import argparse
import json

from .arity import Aggregate, identity, two
from .pulses import absolute, hidden, learn
from .trial import fresh


def propose(k, feedback, risk=.01):
    # The three error budgets below concern the update law, not calibration.
    singles = tuple((j,) for j in range(k))
    used = []
    def measure(schedule, n):
        if len(schedule) == 1:  # transposition of two raw events
            n = ceil((k*k/4)*log(3*k*k/risk))
        used.append(n)
        return feedback(singles, schedule, n, True)

    def size(m):
        gap = 2/(m*(m-1)**2)
        return ceil(2*log(6*m**3/risk)/gap**2)

    blocks, table, family, lookup, margin = learn(k, measure, size)
    if not family:
        raise ValueError("no law explains the estimates")
    m = len(blocks)
    alternatives = [z for z, _ in family]
    if len(family) > 1:
        # The test is generated only for identities not already excluded.
        trials = ceil((8 if m == 2 else m*m)*log(3*len(family)/risk))
        family = [(z, t) for z, t in family if feedback(blocks, identity(m, z), trials)]
    if len(family) != 1:
        raise ValueError("terminal experiment did not isolate an update")
    return family[0], lookup, dict(alphabet_classes=m, candidates=alternatives,
                                    margin=margin, paired_repetitions=used[-1])


def run(kind, seed):
    env = two(seed) if kind == "binary" else hidden(kind, seed)
    lab = Aggregate(env, seed+2000)
    (z, rule), lookup, data = propose(env.k, lab.count)

    def sample(rows, n, call):
        s, q, a, r = next(fresh(env, rows, 900000+seed*1000+call, 1, n))
        return s, q, a ^ (1-r)

    # Single fixed length suffices after identifying the absolute law.
    rows, actions, calls, events, _ = absolute([(z, rule)], lookup, sample, lengths=(128,))
    seen = [(0, env.initial)]
    for a, b in seen:
        for e in range(env.k):
            pair = rows[a][e], env.transitions[b][e]
            if pair not in seen:
                seen.append(pair)
    correct = all(actions[a] == env.answers[b] for a, b in seen)
    return dict(data, seed=seed, kind=kind, trials=dict(lab.trials), tasks=lab.tasks,
                events=lab.events, calibration_jobs=calls, calibration_events=events,
                selected=z, correct=correct, record_bits=(len(rows)-1).bit_length(),
                table_bits=len(rows)*(env.k*(len(rows)-1).bit_length()+env.q))


def study():
    return [run(kind, 29900+i) for kind in ("binary", "cycle", "permutations")
            for i in range(4)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    raw = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(raw, encoding="utf-8")
    print(raw, end="")
