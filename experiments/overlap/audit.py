"""Per-field changes hidden by exact match and an equal-information control."""

import argparse
from collections import Counter
import json
from pathlib import Path
import zlib

from .compile import LIMITS, learn, opportunities, outcomes, score
from .credit import Receipt, issue
from .events import records


def renamed(stream, demand):
    """Keep the full order of equality classes and lengths, never their values."""
    dest = bytearray()

    def put(n):
        while n >= 128:
            dest.append(128 | (n & 127))
            n >>= 7
        dest.append(n)

    routes = sorted({p for p, _ in stream})
    put(len(routes))
    for p in routes:
        dest.extend(p.to_bytes(4, "big"))
    indices = {p: i for i, p in enumerate(routes)}
    codes = {}
    put(len(stream))
    for p, v in stream:
        put(indices[p])
        if v not in codes:
            codes[v] = len(codes)
            put(codes[v])
            put(len(v.encode()))
        else:
            put(codes[v])
    put(len(demand))
    for (a, b), v in demand:
        dest.extend(a.to_bytes(4, "big")+b.to_bytes(4, "big"))
        put(codes[v])
    return zlib.compress(bytes(dest), 9)


def paired(a, b):
    result = Counter()
    for old, new in zip(a, b, strict=True):
        result["jobs"] += 1
        result["fields"] += len(old)
        for j, label in enumerate(("available", "filled")):
            before = [t[j] for t in old]
            after = [t[j] for t in new]
            gained = sum(y and not x for x, y in zip(before, after, strict=True))
            lost = sum(x and not y for x, y in zip(before, after, strict=True))
            result[label] += sum(after)
            result[label+"_gain"] += gained
            result[label+"_loss"] += lost
            result[label+"_jobs_harmed"] += int(lost > 0)
            result[label+"_loss_in_failed_pairs"] += lost if not any((all(before), all(after))) else 0
            result[label+"_jobs_gain"] += int(all(after) and not all(before))
            result[label+"_jobs_loss"] += int(all(before) and not all(after))
            result["all_"+label] += int(all(after))
    return result


def configs(train):
    ranking = [p for p, _ in opportunities(train).most_common()]
    controls = [score(train, tuple((True, (p,)) for p in ranking[:i]))
                for i in range(1, min(12, len(ranking))+1)]
    base = max(controls, key=lambda r: r.utility)
    return {
        "separate": base,
        "warm": learn(train, start=base.program)[0][-1],
        "warm_jobs": learn(train, start=base.program, protect=True)[0][-1],
        "warm_fields": learn(train, start=base.program, protect="fields")[0][-1],
        "singletons": learn(train, singletons=True)[0][-1],
        "revised": learn(train)[0][-1],
        "protected": learn(train, protect=True)[0][-1],
        "fields": learn(train, protect="fields")[0][-1],
    }


def run(root):
    output = {}
    for domain in ("airline", "retail"):
        data = list(records(root, domain, {}))
        stats = Counter()
        results = {b: {} for b in LIMITS}
        for hold in (0, 1):
            train, test = [], []
            for model, p in data:
                if not p or not p.success:
                    continue
                if model == "gpt-4o" and p.fold != hold:
                    packet = issue(p.stream, p.demand).packet()
                    alt = renamed(p.stream, p.demand)
                    train.append(Receipt.unpack(packet))
                    stats.update(dict(packets=len(packet), renamed=len(alt), jobs=1,
                                      packet_smaller=int(len(packet) < len(alt))))
                if model != "gpt-4o" and p.fold == hold:
                    test.append(issue(p.stream, p.demand))
            fitted = configs(train)
            for budget in LIMITS:
                old = list(outcomes(test, fitted["separate"], budget))
                for name, config in fitted.items():
                    changes = paired(old, outcomes(test, config, budget))
                    results[budget].setdefault(name, Counter()).update(changes)
        output[domain] = dict(storage=stats, by_cap=results)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().tau), indent=2, sort_keys=True))
