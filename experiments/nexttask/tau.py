"""Offline assessment of accepting a first outcome versus an independent fallback.

Only this module sees the two archived rewards. No attempt is re-executed.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import sqrt
from pathlib import Path
import random
import statistics

from .learn import (Machine, Margins, contrast, enough, fit, motifs, net, propose,
                    record, size)


@dataclass(frozen=True)
class Pair:
    task: int
    events: tuple
    recent: tuple
    outcomes: tuple
    costs: tuple


def visible(trace):
    """Tokenize only tool receipts. Object keys are for the manual comparator."""
    events, addresses = [], {}
    calls = {}
    for z in trace:
        for act in z.get("tool_calls") or ():
            args = act["function"]["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls[act.get("id")] = args if isinstance(args, dict) else {}
        if z["role"] != "tool":
            continue
        value = str(z.get("content") or "")
        flag = "-" if value.lower().startswith("error") else ("0" if not value else "+")
        token = flag+z["name"]
        events.append(token)
        ref = calls.get(z.get("tool_call_id"), {})
        key = next((str(ref[k]) for k in ("order_id", "reservation_id", "user_id", "product_id")
                    if k in ref), z["name"])
        addresses[key] = token
    return tuple(events) or ("empty",), tuple(sorted(addresses.values()))


def pairs(root, name):
    data = json.loads((root/(name+".json")).read_bytes())
    raw = {(t["task_id"], t["trial"]): t for t in data}
    if len(raw) != len(data):
        raise ValueError("duplicate trial")
    samples = []
    for task, trial in sorted(raw):
        if trial % 2:
            continue
        a, b = raw[task, trial], raw[task, trial+1]
        events, recent = visible(a["traj"])
        costs = tuple(sum(v["role"] == "tool" for v in x["traj"]) for x in (a, b))
        y = a["reward"], b["reward"]
        if not all(v in (0, 1) for v in y):
            raise ValueError("expected binary outcome")
        samples.append(Pair(task, events, recent, tuple(map(int, y)), costs))
    if 2*len(samples) != len(data):
        raise ValueError("missing first trial")
    return samples


def split(samples, fold, rng):
    train_ids = sorted({x.task for x in samples if x.task % 5 != fold})
    rng.shuffle(train_ids)
    first = set(train_ids[:len(train_ids)//2])
    a, b, test = [], [], []
    for x in samples:
        if x.task % 5 == fold:
            test.append(x)
        else:
            action = rng.randrange(2)
            # Strip task identifiers, instructions, metadata and both-arm labels.
            (a if x.task in first else b).append((x.events, action, x.outcomes[action]))
    return a, b, test


def shuffled(rows, rng):
    labels = [[], []]
    for _, a, r in rows:
        labels[a].append(r)
    for v in labels:
        rng.shuffle(v)
    return [(x, a, labels[a].pop()) for x, a, _ in rows]


def collect(rows):
    a = Margins()
    for x, arm, label in rows:
        a.observe(x, arm, label)
    return Margins.restore(a.packet())


def empirical(rows):
    """Pure terminal success rates for each arm, unconditioned on attribution."""
    table = {}
    for x, arm, y in rows:
        record(table, (x[-1], arm), 2*y-1)

    def rate(tail, arm):
        v = table.get((tail, arm), (0, 0))
        return (v[0]+1)/(sum(v)+2)
    return Machine({t for t, _ in table if rate(t, 1) > rate(t, 0)}, {})


def models(a, b, rng):
    archive = collect(a)
    exact = Counter()
    for key, p in propose(archive).items():
        exact[key] = sum(contrast(arm, y) for events, arm, y in a if p.test(events))
    learned, stats = fit(archive, b)
    complete, _ = fit(archive, b, ledger=exact)
    direct, _ = fit(archive, b, direct=True)
    shuffled_fit, _ = fit(collect(shuffled(a, rng)), shuffled(b, rng))
    totals = collect(a+b)
    last = {k for k, v in totals.last.items() if enough(v)}
    # Unrestricted history. Fit a signed decision stump on any earlier word
    # intersected with the last event. Retain all pairs for this comparator.
    joint = {}
    for events, arm, y in a+b:
        for w in motifs(events):
            record(joint, (events[-1], w), contrast(arm, y))
    best = {}
    for (key, w), hit in joint.items():
        for yes in (False, True):
            arm = hit if yes else [n-x for n, x in zip(totals.last[key], hit)]
            value = net(arm)*(-1 if key in last else 1)-sqrt(sum(arm))
            if value > 0:
                best[key] = max(best.get(key, ()), (value, -len(w), w, yes))
    full = Machine(last, {k: x[-2:] for k, x in best.items()})
    stats.update(full_program=size(full.packet()), full_records=size(a+b),
                 last_program=size(Machine(last, {}).packet()))
    return dict(learned=learned, matched=complete, direct=direct, shuffled=shuffled_fit,
                empirical=empirical(a+b),
                latest=Machine(last, {}), full=full), stats


def choices(x, machines):
    yield "off", 0
    yield "retry", 1
    yield "checklist", int(not x.recent or any(t.startswith("-") for t in x.events))
    yield "object", int(not x.recent or any(t.startswith("-") for t in x.recent))
    for k, m in machines.items():
        yield k, m.run(x.events)


def evaluate(samples, seeds):
    per = defaultdict(lambda: defaultdict(Counter))
    meters = []
    example = None
    for seed in seeds:
        for fold in range(5):
            rng = random.Random(1000*seed+fold)
            a, b, test = split(samples, fold, rng)
            machines, usage = models(a, b, rng)
            meters.append(usage)
            if example is None and machines["learned"].rules:
                example = dict(fold=fold, seed=seed, program=machines["learned"].packet())
            usage["runtime"] = 0
            usage["paired_changes"] = 0
            for x in test:
                controller = machines["learned"]
                packet = (0, 0, None)
                for token in x.events:
                    packet = controller.advance(packet, token)
                    usage["runtime"] = max(usage["runtime"],
                                           len(json.dumps(packet, separators=(",", ":")).encode()))
                usage["paired_changes"] += controller.finish(packet) != machines["latest"].run(x.events)
                orig = x.outcomes[0]
                for name, choice in choices(x, machines):
                    y = x.outcomes[choice]
                    per[x.task][name].update(n=1, ok=y, switched=choice,
                                             repaired=int(y > orig), broken=int(y < orig),
                                             calls=x.costs[0]+choice*x.costs[1])
    return per, meters, example


def avg(rows):
    return {k: round(statistics.mean(row[k]/row["n"] for row in rows), 6)
            for k in ("ok", "switched", "repaired", "broken", "calls")}


def summarize(per):
    return {k: avg([v[k] for v in per.values()]) for k in sorted(next(iter(per.values())))}


def intervals(by_domain):
    import numpy as np
    rng = np.random.default_rng(20261227)
    diffs = defaultdict(list)
    for tasks in by_domain.values():
        ids = sorted(tasks)
        draw = rng.integers(len(ids), size=(4000, len(ids)))
        for key in next(iter(tasks.values())):
            if key == "learned":
                continue
            v = np.array([tasks[i]["learned"]["ok"]-tasks[i][key]["ok"] for i in ids])
            diffs[key].append(v[draw])
    return {k: [round(float(x), 6) for x in np.quantile(
        np.concatenate(v, axis=1).mean(axis=1), [0.025, 0.975])] for k, v in diffs.items()}


def run(root, seeds=range(16)):
    report = {}
    joined = defaultdict(lambda: defaultdict(dict))
    for d in ("airline", "retail"):
        for family in ("gpt-4o", "sonnet-35-new"):
            name = family+"-"+d
            samples = pairs(root, name)
            per, meters, first = evaluate(samples, seeds)
            scores = summarize(per)
            for task, vals in per.items():
                for method, row in vals.items():
                    joined[d][task].setdefault(method, []).append(avg([row]))
            report[name] = dict(pairs=len(samples), tasks=len(per),
                                discordant=sum(x.outcomes[0] != x.outcomes[1] for x in samples),
                                max_calls=max(x.costs[0] for x in samples),
                                scores=scores, program_example=first,
                                average={k: round(statistics.mean(v[k] for v in meters), 4)
                                         for k in sorted(set().union(*meters))},
                                peaks={k: max(v[k] for v in meters) for k in (
                                    "evidence", "program", "states", "bits", "full_records", "runtime")})
    combined = defaultdict(dict)
    for d, tasks in joined.items():
        for task, records in tasks.items():
            combined[d][task] = {method: {k: statistics.mean(r[k] for r in rows)
                                           for k in rows[0]} for method, rows in records.items()}
    all_tasks = [s for domain in combined.values() for s in domain.values()]
    report["aggregate"] = {method: {k: round(statistics.mean(row[method][k] for row in all_tasks), 6)
                                    for k in all_tasks[0][method]} for method in all_tasks[0]}
    report["paired_intervals"] = intervals(combined)
    report["seeds"] = list(seeds)
    return report


if __name__ == "__main__":
    import sys
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True))
