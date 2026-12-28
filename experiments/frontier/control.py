"""Holdout for a stronger rival, suggested independently without viewing outcomes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from ..commitment.native import environment, inference, paired
from .audit import ROOT
from .run import COUNT, play, unordered

START = 749000
RULES = ("front", "old", "reuse", "tight_front", "tight_old", "tight_reuse", "shared")
PAIRS = (("front", "old"), ("front", "reuse"), ("tight_front", "tight_old"),
         ("tight_front", "tight_reuse"), ("tight_front", "shared"),
         ("shared", "tight_reuse"), ("shared", "tight_old"))


def batch(seeds):
    env, _ = environment()
    out = []
    different = Counter()
    events = Counter()
    for seed in seeds:
        rows = {}
        paths = {}
        for name in RULES:
            tight = name.startswith("tight_") or name == "shared"
            mode = "front" if name.endswith("front") or name == "shared" else "old"
            r, path, hist = play(env, seed, mode, tight=tight,
                                 reuse=name.endswith("reuse"), shared=name == "shared")
            rows[name] = r
            paths[name] = unordered(path)
            if name.endswith("reuse"):
                events[name] += hist["visible_old"]
        for a,b in PAIRS:
            different[a,b] += paths[a] != paths[b]
        out.append(rows)
    env.close()
    return out, different, events


def study():
    env, origin = environment()
    env.close()
    samples = {m:[] for m in RULES}
    changes = Counter()
    events = Counter()
    batches = [range(i, i+64) for i in range(START, START+COUNT, 64)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for j, (rows, diff, seen) in enumerate(pool.map(batch, batches), 1):
            for r in rows:
                for m in RULES:
                    samples[m].append(r[m])
            changes.update(diff)
            events.update(seen)
            if j % 8 == 0:
                print(len(samples["front"]), flush=True)
    report = dict(origin=origin, start=START, count=COUNT, episodes=COUNT*len(RULES),
                  actions=0, direct=dict(events), methods={}, comparisons={})
    for m, rows in samples.items():
        assert len(rows) == COUNT
        flips = sum(r["flips"] for r in rows)
        report["actions"] += flips
        report["methods"][m] = {"successes":sum(r["complete"] for r in rows),
                                "flips":flips/COUNT, "return":sum(r["ticks"] for r in rows)/(52*COUNT)}
    for a,b in PAIRS:
        comp = paired(52, samples[a], samples[b])
        comp["different_paths"] = changes[a,b]
        comp["completion"] = inference([r["complete"]-s["complete"]
                                        for r,s in zip(samples[a],samples[b])], 1)
        report["comparisons"][a+"-"+b] = comp
    table = ["seed,"+",".join(m+"_"+k for m in RULES for k in ("complete", "ticks", "flips"))]
    for j in range(COUNT):
        table.append(",".join([str(START+j)]+[str(samples[m][j][k]) for m in RULES
                                               for k in ("complete", "ticks", "flips")]))
    (ROOT / "control.csv").write_bytes(("\n".join(table)+"\n").encode("ascii"))
    (ROOT / "control.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    result = study()
    print(result["methods"])
