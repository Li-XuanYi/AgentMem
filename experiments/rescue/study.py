"""One logged plan per constructed task. Fresh verification tasks are charged."""

from collections import Counter
import json
import random

from .learn import verify
from .negative import decode, discover, encode, lift, profile, proofs, record
from .synth import Program, score
from .worlds import retail, sqlite_cases


def archive_for(domain, seed):
    rng = random.Random(500+seed)
    rows = (retail("train", seed, trial=rng) if domain == "retail" else
            sqlite_cases(seed=seed, trial=rng))
    records = [record(t, p, 6) for t in rows for p, ok in t.wins.items() if not ok]
    return decode(encode(records)), len(rows)


def new_pair(seed, bill):
    def ask(ids, i, a, j, b):
        def select(roots, events):
            bill["screened"] += 1
            pair = tuple(ids.get(profile(root, events, 6)) for root in roots)
            if pair == (i, j):
                return a, b
        bill["trials"] += 1
        return retail("train", 100000*seed+bill["trials"], trial=select, mixed=True)
    return ask


def panel(domain, seeds=12):
    cohort = retail() if domain == "retail" else sqlite_cases(5, 444, count=16)
    totals, example = {}, {}
    for seed in range(1, seeds+1):
        records, n = archive_for(domain, seed)
        ids, edges = lift(records, 6)
        clash, forced, _ = proofs(len(ids), edges)
        naive, trace = discover(records)
        attempts = {"first_consistent": (naive, Counter()),
                    "no_probes": (verify(records, None, budget=0)[0], Counter())}
        if domain == "retail":
            for policy in ("direct", "balanced", "joint"):
                bill = Counter()
                p, log = verify(records, new_pair(seed, bill), policy=policy)
                bill["refuted"] = sum(step["refuted"] for step in log)
                bill["positives"] = sum(step["observed"] for step in log)
                attempts[policy] = p, bill
        if seed in (1, 8):
            example[seed] = dict(calls=n, negatives=len(records), curve=trace,
                                 finest=len(ids), forced=len(forced),
                                 archive_bytes=len(encode(records)))
        for policy, (prog, bill) in attempts.items():
            t = totals.setdefault(policy, Counter())
            t.update(bill)
            t["seeds"] += 1
            t["logged"] += n
            t["failed_only"] += len(records)
            t["peak_archive"] = max(t["peak_archive"], len(encode(records)))
            if not prog:
                t["refused"] += 1
                continue
            t["issued"] += 1
            t.update(score(prog, cohort))
    return {"examples": example, "totals": totals}


def long_jobs(domain):
    archive, _ = archive_for(domain, 1)
    p, _ = verify(archive, None, budget=0)
    if domain == "retail":
        test = retail(filler=4096)
        broken = retail(fault=True)
    else:
        test = sqlite_cases(6, 45, 24, filler=4096)
        broken = None
    n = len(test[0].roots)
    width, _ = p.tables()
    report = dict(program_bytes=len(p.binary()), registers_including_root=width,
                  live_bytes_including_roots=n*(width*8+1),
                  min_events=min(len(row.events) for row in test),
                  rules=p.rules, normal=score(p, test, wire=True),
                  no_change=score(Program(0, ()), test))
    # Delete each retained rule without rewriting the others.
    report["ablate"] = [score(Program(p.default, p.rules[:i]+p.rules[i+1:]), test)
                         for i in range(len(p.rules))]
    if broken:
        report["missing_callbacks"] = score(p, broken)
        # Bound any policy on collision groups, using only observed profiles.
        groups = {}
        for t in broken:
            key = tuple(profile(root, t.events, 6) for root in t.roots)
            counts = groups.setdefault(key, Counter())
            counts.update(t.wins)
        report["missing_profiles_best"] = sum(max(v.values()) for v in groups.values())
    return report


def run():
    return {d: {"training": panel(d), "long": long_jobs(d)}
            for d in ("retail", "sqlite")}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
