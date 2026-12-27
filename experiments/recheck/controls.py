"""Secondary control. Freeze the discovered states and late programs."""

from json import dumps, loads
from pathlib import Path
from random import Random

from .learn import Policy, Program
from .world import Trials, apply, config, mode, result


def compare(item):
    seed = item["seed"]
    model = item["program"]
    p = Program(tuple(Policy(**x) for x in model["policies"]), model["tests"],
                model["rows"], model["choices"])
    trials = Trials(seed + 2020)
    trials.order = item["order"]
    reps = {0: ()}
    todo = [0]
    while todo:
        s = todo.pop()
        for i, t in enumerate(p.rows[s]):
            if t not in reps:
                reps[t] = reps[s] + (i,)
                todo.append(t)
    keys = [(s, j) for s in sorted(reps) for j in range(len(p.policies))]
    grade = [trials.prepare(reps[s]) for s, j in keys]
    observed = dict.fromkeys(keys, 0)
    shuffled = observed.copy()
    rng = Random(seed + 71)
    for _ in range(32):
        bits = [int(score(p.policies[j])) for score, (_, j) in zip(grade, keys)]
        for k, b in zip(keys, bits):
            observed[k] += b
        rng.shuffle(bits)
        for k, b in zip(keys, bits):
            shuffled[k] += b
    if sum(observed.values()) != sum(shuffled.values()):
        raise AssertionError("Broken permutation control")

    def assignment(scores):
        return [max(range(len(p.policies)), key=lambda j: scores[s, j])
                for s in sorted(reps)]

    real, control = assignment(observed), assignment(shuffled)
    rng = Random(seed + 12)
    totals = dict(real=0, shuffled=0, fixed=0, repairs=0, regressions=0)
    for _ in range(120):
        ini, s = config(), 0
        for _ in range(256):
            op = rng.randrange(7)
            apply(ini, trials.order[op])
            s = p.rows[s][op]
        u = rng.getrandbits(1)
        x = y = u
        ones, manual, rule = 0, u, mode(ini)
        for _ in range(512):
            r = rng.getrandbits(1)
            ones += r
            if rule == 2:
                manual ^= r
            elif rule == 1:
                manual = r
            for e in (r, r ^ 1):
                a, b = p.policies[real[s]], p.policies[control[s]]
                x = (a.a, a.b)[e][x]
                y = (b.a, b.b)[e][y]
        label = result(rule, u, ones, r)
        good, base = a.read(x) == label, b.read(y) == label
        totals["real"] += good
        totals["shuffled"] += base
        totals["fixed"] += manual == label
        totals["repairs"] += good and not base
        totals["regressions"] += base and not good
    return dict(seed=seed, training_calls=32*len(keys), total_positive=sum(observed.values()),
                real=real, permuted=control, test=totals)


if __name__ == "__main__":
    data = loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
    print(dumps([compare(row) for row in data], indent=2))
