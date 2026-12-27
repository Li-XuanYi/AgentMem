"""Run the isolated task folds. Persist aggregate statistics, never benchmark text."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

from .bench import DOMAINS, load, bytesize, fingerprints
from .learn import fit
from .tape import Tape


D, K, REPEATS = 16, 4, 12


class Binding:
    """A pure post-installation program. Cache is for repeated evaluator draws only."""

    def __init__(self, program):
        self.program = program
        self.updates = lru_cache(maxsize=2048)(program.updates)
        self.start = program.start

    def step(self, state, raw, reset):
        return self.program.step(state, self.updates(raw), reset)

    def eligible(self, reverse_rank, raw):
        return bool(self.updates(raw))


def decode(execute, reader):
    factual = execute(0)
    branch = reader.challenge(factual, K)
    scores = reader.scores(factual)
    alternate = reader.scores(execute(branch)) if branch else scores
    # One diagnostic rule, chosen before running the outcome table.
    # Prefer the candidate with the largest worst score across both states.
    return [int(v.argmax()) for v in (scores, alternate, np.minimum(scores, alternate))], branch


def original(x, program, rng):
    # Direct reference from time zero. Reset bits at surviving steps are never redrawn.
    resets = [rng.randrange(D) == 0 for _ in x.history]
    indices = [i for i, row in enumerate(x.history) if program.eligible(0, row)][-K:][::-1]

    def execute(branch):
        drop = indices[branch-1] if branch else None
        state = program.start()
        for i, (raw, bit) in enumerate(zip(x.history, resets)):
            if i != drop:
                state = program.step(state, raw, bit)
        return state

    return execute


def delayed(x, program, rng):
    tape = Tape(D, K, rng)
    for raw in x.history:
        tape.write(raw)
    # Audit-only. The writer, reader and selector never see these measurements.
    length = len(tape._raw)
    runner = tape.seal(program.eligible, rng)
    return lambda i: runner(program, i), length


def prediction(x, policies, rng, record):
    p = policies["credit"]
    read = p.reader(x)
    base = {"blind": int(read.base.argmax())}
    for name, model in policies.items():
        base[name] = int(model.reader(x).scores(model.stream(x.history)).argmax())
    record["steps"] += len(x.history)
    record["full_bytes"] += bytesize(x.history)
    record["raw_rows"] += 1
    program = Binding(p)
    result = []
    for _ in range(REPEATS):
        execute, retained = delayed(x, program, rng)
        (a, b, c), branch = decode(execute, read)
        (r, s, t), _ = decode(original(x, program, rng), read)
        latest = program.start()
        for row in x.history[-retained:]:
            latest = program.step(latest, row, False)
        recent = int(read.scores(latest).argmax())
        record.update(draws=1, retained=retained, chosen=int(bool(branch)), flipped=int(a != b),
                      beyond_first=int(branch > 1))
        result.append(dict(**base, delayed=a, challenged=b, robust=c, from_start=r,
                           full_challenge=s, full_robust=t, recent=recent))
    record["example_tape_bytes"] += bytesize(x.history[-retained:])
    return result


def domain_study(root, name, seed):
    data, groups = load(root, name)
    rng = Random(seed)
    metrics, costs, folds = defaultdict(Counter), Counter(), []
    for fold in range(5):
        # The fitting API receives only observation sequences, action menu and terminal bits.
        train = [tuple(zip(p.x, p.y)) for p in data if p.fold != fold]
        test = [p for p in data if p.fold == fold]
        models = {mode: fit(train, mode) for mode in ("credit", "direct", "shuffle")}
        folds.append(dict(holdout=len(test), tests=len(models["credit"].rules),
                          policy_bytes={m: p.size() for m, p in models.items()}))
        for pair in test:
            sides = [prediction(x, models, rng, costs) for x in pair.x]
            for left, right in zip(*sides):
                for method in left:
                    hits = [y[arm[method]] for arm, y in zip((left, right), pair.y)]
                    base = [y[arm["blind"]] for arm, y in zip((left, right), pair.y)]
                    recent = [y[arm["recent"]] for arm, y in zip((left, right), pair.y)]
                    metrics[method].update(
                        pairs=int(all(hits)), arms=sum(hits), long_pairs=int(all(hits) and pair.distance >= 20),
                        fixed=sum(h > b for h, b in zip(hits, base)),
                        broken=sum(h < b for h, b in zip(hits, base)),
                        better_recent=sum(h > r for h, r in zip(hits, recent)),
                        worse_recent=sum(h < r for h, r in zip(hits, recent)))
    return dict(groups=groups, long_count=sum(p.distance >= 20 for p in data),
                training_reward_bits=sum(len(x.menu) for p in data for x in p.x),
                folds=folds, metrics=metrics, cost=costs)


def study(root):
    results = {}
    total, cost = defaultdict(Counter), Counter()
    for i, domain in enumerate(DOMAINS):
        report = domain_study(root, domain, 100 + i)
        results[domain] = report
        for mode, row in report["metrics"].items():
            total[mode].update(row)
        cost.update(report["cost"])
    return dict(repeats=REPEATS, d=D, k=K, by_domain=results, total=total, cost=cost,
                files=fingerprints(root))


if __name__ == "__main__":
    result = study(Path(sys.argv[1]))
    Path(__file__).with_name("dc.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(result["cost"])
    for name, counts in result["total"].items():
        print(name, counts)
