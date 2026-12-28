"""Exploratory challenge with tighter allocation and public random controls."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import random

from ..commitment.native import environment, inference, paired
from .audit import ROOT
from .run import COUNT, START, play, unordered

SECOND = 746000
RULES = ("front", "old", "tight_front", "tight_old", "random", "dark")


def disagreements():
    env, _ = environment()
    cases = []
    with (ROOT / "pairs.csv").open(encoding="ascii") as src:
        for line in csv.DictReader(src):
            if line["front_complete"] == line["old_complete"]:
                continue
            seed = int(line["seed"])
            paths = []
            for m in ("front", "old"):
                row, path, _ = play(env, seed, m)
                for key in ("complete", "ticks", "flips"):
                    assert row[key] == int(line[m+"_"+key])
                paths.append(list(zip(path[::2], path[1::2], strict=True)))
            both = list(zip(*paths))
            first = next(i for i, (x,y) in enumerate(both) if x != y)
            split = next(i for i, (x,y) in enumerate(both) if set(x) != set(y))
            cases.append(dict(seed=seed, gain=int(line["front_complete"])*2-1,
                              first_ordered_difference=first+1, first_set_difference=split+1,
                              front=paths[0][split], old=paths[1][split]))
    env.close()
    assert len(cases) == 53 and sum(c["gain"] for c in cases) == 39
    return cases


def random_play(env, seed, mask):
    rng = random.Random(seed+10_000_000)
    obs, _ = env.reset(seed=seed)
    ret = 0
    for t in range(104):
        if mask:
            a = rng.choice([i for i,x in enumerate(obs.tolist()) if x == 13])
        else:
            a = rng.randrange(52)
        obs, r, done, timeout, _ = env.step(a)
        ret += r
        if done or timeout:
            break
    assert done or timeout
    # An illegal first action can incur a single-card half-tick penalty.
    return dict(complete=int(done), ticks=round(104*ret)/2, flips=t+1)


def group(seeds):
    env, _ = environment()
    out = []
    events = Counter()
    for seed in seeds:
        result = {}
        for tight in (False, True):
            for m in ("front", "old"):
                r, _, _ = play(env, seed, m, tight=tight)
                result[("tight_" if tight else "")+m] = r
        result["random"] = random_play(env, seed, False)
        result["dark"] = random_play(env, seed, True)
        left, a, diag = play(env, seed, "front", match=True)
        right, b, _ = play(env, seed, "old", match=True)
        assert unordered(a) == unordered(b) and left == right
        events.update(diag)
        out.append(result)
    env.close()
    return out, events


def study():
    cases = disagreements()
    env, origin = environment()
    env.close()
    report = dict(origin=origin, original_cases=cases, original_replay_actions=0,
                  start=SECOND, count=COUNT, methods={}, comparisons={})
    targets = {c["seed"] for c in cases}
    with (ROOT / "pairs.csv").open(encoding="ascii") as f:
        for row in csv.DictReader(f):
            if int(row["seed"]) in targets:
                report["original_replay_actions"] += int(row["front_flips"])+int(row["old_flips"])
    assert SECOND >= START+COUNT
    samples = {m:[] for m in RULES}
    events = Counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        batches = [range(i, i+64) for i in range(SECOND, SECOND+COUNT, 64)]
        for j, (results, counts) in enumerate(pool.map(group, batches), 1):
            for rows in results:
                for m, r in rows.items():
                    samples[m].append(r)
            events.update(counts)
            if j % 8 == 0:
                print(len(samples["front"]), flush=True)
    report["matched_front_events"] = dict(events)
    report["new_episodes"] = (len(RULES)+2)*COUNT
    report["new_actions"] = 2*sum(events.values())
    for m, rows in samples.items():
        assert len(rows) == COUNT
        flips = sum(r["flips"] for r in rows)
        report["new_actions"] += flips
        report["methods"][m] = {"successes":sum(r["complete"] for r in rows),
                                "flips":flips/COUNT, "return":sum(r["ticks"] for r in rows)/(52*COUNT)}
    for tag in ("", "tight_"):
        a, b = samples[tag+"front"], samples[tag+"old"]
        comp = paired(52, a, b)
        comp["completion"] = inference([r["complete"]-s["complete"] for r,s in zip(a,b)], 1)
        report["comparisons"][tag+"front"] = comp
    table = ["seed,"+",".join(m+"_"+k for m in RULES for k in ("complete", "ticks", "flips"))]
    for j in range(COUNT):
        table.append(",".join([str(SECOND+j)]+[str(samples[m][j][k]) for m in RULES
                                               for k in ("complete", "ticks", "flips")]))
    (ROOT / "stress.csv").write_bytes(("\n".join(table)+"\n").encode("ascii"))
    (ROOT / "stress.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    result = study()
    print(result["methods"])
    print(result["comparisons"])
