"""Held-out J1/J2 run against the upstream offline simulator."""
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import generate_world
from scripts.generate_tape import render, tape_rows

from .codec import PRIORITIES, pack, unpack
from .fit import MODEL
from .policy import arrivals, simulate
from .scores import paired, score_all
from .source import oracle, run
from .witnesses import analyze

OUT = Path(__file__).parent / "results"
PAPER = {
    9828: (547, "dce0c829746af87acf655b097704a686f3bc8f6fcb5324f3e98da8c20a8c35aa"),
    1007: (616, "2f1d5b8747ec85441edd0a962c57f213e97d3f6117ca17ca121e452e6a905842"),
    4242: (505, "9a5f647429eb2d9cfa58bd7ae03f79ab57c36cabf1f3cee4709d608913de0b2b"),
}


def same(a, b):
    return a.keys() == b.keys() and all(
        Counter(a[d].actions) == Counter(b[d].actions) and
        Counter(a[d].report_rows) == Counter(b[d].report_rows) and
        a[d].report_submitted == b[d].report_submitted for d in a)


def trial(seed):
    if seed in PAPER:
        rows = tape_rows(seed, 14)
        assert (len(rows), hashlib.sha256(render(rows).encode()).hexdigest()) == PAPER[seed]
    world = generate_world(seed, 14)
    past, checkpoints, traces = run(world)
    assert same(past, oracle.oracle_run(world))
    for days in checkpoints.values():
        for d, case in days.items():
            assert unpack(pack(case, case.report(d), "full"), "full") == case
    inbox, cutoffs, families = arrivals(world)
    assert traces == {name: {d: tuple(x[2] for x in incoming[name])
                             for d, incoming in inbox.items() if name in incoming}
                      for name in families}
    ids = json.loads(MODEL.read_text(encoding="utf8"))["permutation_id"]
    modes = {name: name for name in ("full", "base", "radix", "recent", "error")}
    modes.update({name: PRIORITIES[i] for name, i in ids.items()})
    submitted, ledger, cache = {}, {}, {}
    for name, mode in modes.items():
        if mode not in cache:
            cache[mode] = simulate(inbox, cutoffs, mode)
        submitted[name], costs = cache[mode]
        model_bytes = int(name in ids and name != "fixed")
        ledger[name] = dict(costs, model_bytes=model_bytes, unmatched=costs["unmatched"],
                            total_peak=costs["peak_bytes"] + model_bytes)
    assert same(submitted["full"], past)
    metrics = score_all(world, submitted, families)
    assert metrics["full"]["score"] == 1.0
    results = [dict(seed=seed, policy=k, cases=len(families), **ledger[k], **row)
               for k, row in metrics.items()]
    return results, (seed, checkpoints, traces)


def save(name, value):
    (OUT / (name + ".json")).write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf8", newline="\n")


def evaluate(pool, name, seeds):
    rows, records, differences = [], [], []
    for scores, record in pool.map(trial, seeds):
        rows.extend(scores)
        records.append(record)
        transfer = {row["policy"]: row["transfer"] for row in scores}
        differences.append(transfer["learned"] - transfer["radix"])
        if len(records) % 8 == 0:
            print(name, len(records), flush=True)
    columns = sorted(set().union(*(r.keys() for r in rows)) - {"seed", "policy"})
    with (OUT / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "policy", *columns], restval=0, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for policy in transfer:
        sample = [r for r in rows if r["policy"] == policy]
        mean = ("action", "transfer", "report_exact", "score", "action_macro", "report_macro")
        summary[policy] = {key: fmean(r[key] for r in sample) for key in mean}
        for key in columns:
            if key in mean or key.startswith("day_"):
                continue
            reducer = max if key in ("peak_bytes", "model_bytes", "total_peak") else sum
            summary[policy][key] = reducer(r.get(key, 0) for r in sample)
    save(name + "_scores", dict(policies=summary, paired=paired(differences)))
    print(name, "scored", flush=True)
    save(name + "_witnesses", analyze(records))
    print(name, "complete", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        evaluate(pool, "paper", tuple(PAPER))
        evaluate(pool, "fresh", range(541000, 541064))
