"""Additional challenges specified in FOLLOWUP.md after the seed-29 anomaly."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from .study import K, compress, packet, targets
from .summary import dot
from .synthesis import Trial, fit, invent_tests, predict


def outputs(events, model, default):
    if not model:
        return default
    tag = a = b = 0
    gate, rules = model
    one, two = rules[0], rules[1]
    for x in events:
        event = x << (K*tag)
        a = one.step(a, event)
        b = two.step(b, event)
        tag ^= dot(gate or 0, x)
    return a, b


def measure(seed):
    rng = Random(seed)
    code = [1 << i for i in range(K)]
    rng.shuffle(code)
    data = []
    for _ in range(96):
        row = packet(rng, 256)
        record, _ = compress([code[x] for x in row])
        q, act = rng.randrange(2), rng.randrange(2)
        data.append(Trial(record, q, act, int(targets(row)[q] == act)))
    del row, record
    default = tuple(Counter(t.label for t in data if t.request == q).most_common(1)[0][0]
                    for q in (0, 1))
    first, _ = fit(data)
    tests = invent_tests(data, first) if first else []
    results = {}
    versions = {"initial": first}
    short = None
    if tests:
        n, word, q, opponent = tests[0]
        short = ([code.index(1 << j) for j in word], q)
    else:
        n = 1
    probes = {"active": short,
              "random": ([rng.randrange(K) for _ in range(n)], rng.randrange(2)),
              "known_question": (packet(rng, n), 1),
              "extra": (packet(rng, 256), rng.randrange(2))}
    for name, proposed in probes.items():
        versions[name] = first
        stats = results[name] = Counter()
        if proposed is None or first is None:
            stats["missing"] = 1
            continue
        row, q = proposed
        if row.count(0) % 2:
            stats["invalid"] = 1
            continue
        record, _ = compress([code[x] for x in row])
        act = predict(first, record, q)
        if name == "active":
            assert act != predict(opponent, record, q)
        challenge = Trial(record, q, act, int(targets(row)[q] == act))
        stats["calls"] = 1
        stats["failures"] = 1-challenge.reward
        # If the current prediction holds, adding a satisfied constraint cannot
        # make a previously inconsistent earlier model fit the expanded set.
        if not challenge.reward:
            new, _ = fit([*data, challenge])
            if new is not None:
                versions[name] = new
            else:
                stats["refit_failed"] = 1

    results["initial"] = Counter()
    for length, group in ((1025, "odd"), (1024, "even")):
        for _ in range(32):
            row = packet(rng, length)
            target = targets(row)
            events = [code[x] for x in row]
            before = outputs(events, first, default) == target
            for name, rule in versions.items():
                good = outputs(events, rule, default) == target
                results[name][group] += int(good)
                results[name]["fixed"] += int(good and not before)
                results[name]["broken"] += int(before and not good)
    return dict(seed=seed, fitted=first is not None, length=n if tests else None, results=results)


def aggregate(rows):
    return {name: {metric: sum(r["results"][name].get(metric, 0) for r in rows)
                   for metric in ("odd", "even", "fixed", "broken", "calls", "invalid",
                                  "missing", "failures", "refit_failed")}
            for name in rows[0]["results"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    opts = p.parse_args()
    rows = [measure(i) for i in range(100, 124)]
    report = dict(total=aggregate(rows), rows=rows)
    if opts.save:
        Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n",
                                                      encoding="utf-8")
    print(report["total"])
