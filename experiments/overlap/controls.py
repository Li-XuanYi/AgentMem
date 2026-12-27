"""Post hoc controls. Permute the gate, preserving tie order and cohort sizes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

from .compile import estimate, learn, positions
from .credit import Receipt, issue
from .events import records


def select(rows, flags, rng, matched):
    """Match by the ordered list of requested destination fields, if specified."""
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        key = tuple(d[0] for d, _ in r.slots) if matched else ()
        buckets[key].append(i)
    chosen = set()
    for ids in buckets.values():
        n = sum(flags[i] for i in ids)
        chosen.update(rng.sample(ids, n))
    return [r for i, r in enumerate(rows) if i in chosen]


def measure(train, test):
    program = learn(train)[0][-1]
    rows = positions(test, program.program)
    _, jobs, _, filled = estimate(rows, program.program, 512, program.reader)
    return Counter(complete=sum(ok for _, ok in jobs), filled=filled,
                   available=sum(kept for kept, _ in jobs))


def trial(args):
    root, domain, hold, seeds = args
    train, flags, test = [], [], []
    for model, p in records(root, domain, {}):
        if not p:
            continue
        if model == "gpt-4o" and p.fold != hold:
            train.append(Receipt.unpack(issue(p.stream, p.demand).packet()))
            flags.append(p.success)
        if model != "gpt-4o" and p.fold == hold and p.success:
            test.append(issue(p.stream, p.demand))
    result = {"success": measure([r for r, ok in zip(train, flags) if ok], test),
              "no_filter": measure(train, test)}
    for seed in range(seeds):
        for matched in (False, True):
            # Separate RNGs for each fold and type, stable across Python processes.
            rng = random.Random(20261227 + seed*4 + hold*2 + int(matched))
            selected = select(train, flags, rng, matched)
            key = "matched" if matched else "random"
            result[f"{key}_{seed}"] = measure(selected, test)
    return result


def run(root, seeds=12, workers=2):
    output = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for domain in ("airline", "retail"):
            first, second = pool.map(trial, [(root, domain, i, seeds) for i in (0, 1)])
            merged = {}
            for key, res in first.items():
                res.update(second[key])
                merged[key] = res
            output[domain] = merged
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args.tau, args.seeds, args.workers), sort_keys=True, indent=2))
