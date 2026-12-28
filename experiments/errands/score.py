"""Paired estimates. The official expert comparison is the only primary test."""
from collections import Counter
import csv
import json
from statistics import mean,median

from .progress import MODES
from .run import LEVELS, OUT, WIDTH, load


def paired(rows, other, focal="ledger"):
    a = [r["arms"][focal] for r in rows]
    b = [r["arms"][other] for r in rows]
    changes = [x["reward"]-y["reward"] for x,y in zip(a,b,strict=True)]
    wins = sum(x>0 for x in changes)
    losses = sum(x<0 for x in changes)
    success = [x["success"]-y["success"] for x,y in zip(a,b,strict=True)]
    steps = [y["steps"]-x["steps"] for x,y in zip(a,b,strict=True)]
    return dict(n=len(rows),avg_delta=mean(changes),better=wins,worse=losses,
                repairs=success.count(1),harms=success.count(-1),steps_saved=sum(steps),
                fewer_steps=sum(x>0 for x in steps),more_steps=sum(x<0 for x in steps),
                differ_from_ledger=sum(bool(r["split"]) for r in b) if focal=="ledger" else None)


def inference(rows):
    import numpy as np
    n = len(rows)
    diff = np.array([r["arms"]["ledger"]["reward"]-r["arms"]["expert"]["reward"]
                     for r in rows])
    used = diff[diff!=0]
    rng = np.random.default_rng(947)
    obs = abs(diff.sum())
    extreme = 0
    for _ in range(100):
        signs = rng.integers(0,2,size=(1000,len(used)),dtype=np.int8)*2-1
        extreme += int((abs(signs@used)>=obs-1e-12).sum())
    rng = np.random.default_rng(948)
    boot = np.concatenate([rng.choice(diff,size=(250,n)).mean(axis=1) for _ in range(40)])
    return dict(randomization_p=(1+extreme)/100001,ci=np.quantile(boot,[.025,.975]).tolist())


def distribution(values):
    if not values:
        return {"n":0}
    return dict(n=len(values),median=median(values),min=min(values),max=max(values))


def summarize(rows):
    counts = Counter(r["layout"] for r in rows)
    stats = {m:{} for m in MODES}
    for name in stats:
        arm = [r["arms"][name] for r in rows]
        stats[name] = dict(reward=mean(a["reward"] for a in arm),
                           successes=sum(a["success"] for a in arm),
                           steps=sum(a["steps"] for a in arm),
                           truncations=sum(a["truncated"] for a in arm),
                           runs=sum(a["run"] for a in arm),
                           executed_steps=sum(a["run"]*a["steps"] for a in arm))
    comparison = {k:paired(rows,k) for k in MODES if k!="ledger"}
    comparison["expert"].update(inference(rows))
    groups = {}
    for r in rows:
        d = Counter(r["diag"])
        labels = ["then".join(map(str,r["widths"]))]
        if d["eligible"]:
            labels.append("eligible")
        if d["first"]:
            labels.append("early_match")
            labels.append("repeat" if d["writes"]>1 else "once")
            if d["both"]:
                labels.append("also_at_close")
            if not d["both"] and d["age"]>=16:
                labels.append("age16")
            if not d["both"] and d["age"]>=32:
                labels.append("age32")
        if r["arms"]["early"]["split"]:
            labels.append("early_split")
            assert d["first"] and d["close"] and r["arms"]["early"]["split"]>d["close"]
        if r["arms"]["serial"]["split"] and not r["arms"]["early"]["split"]:
            labels.append("serial_only")
        for group in labels:
            groups.setdefault(group,[]).append(r)
    strata = {k:{m:paired(rs,m) for m in ("expert","early","skip","serial")}
              for k,rs in groups.items()}
    split = groups.get("early_split",[])
    delay = {k:distribution([r["diag"][k] for r in split]) for k in ("age","oldest")}
    delay["to_first_action"] = distribution(
        [r["arms"]["early"]["split"]-r["diag"]["first"] for r in split])
    delay["from_last_to_action"] = distribution(
        [r["arms"]["early"]["split"]-r["diag"]["last"] for r in split])
    return dict(n=len(rows),distinct_resets=len(counts),methods=stats,comparison=comparison,
                serial_vs_expert=paired(rows,"expert","serial"),groups=strata,delay=delay,errors=0)


DIAG = ("eligible","first","last","writes","close","both","age","oldest")
FIELDS = ("reward","steps","success","truncated","split","run")


def main():
    OUT.mkdir(exist_ok=True)
    summary = {}
    with (OUT/"episodes.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["level","seed","stages",*DIAG,"policy",*FIELDS])
        for level,(name,seeds) in LEVELS.items():
            rows = [r for seed in seeds[::WIDTH] for r in load(level,seed)]
            for r in rows:
                for m in MODES:
                    writer.writerow([level,r["seed"],"+".join(map(str,r["widths"])),
                                     *(r["diag"].get(k,0) for k in DIAG),m,
                                     *(r["arms"][m][k] for k in FIELDS)])
            summary[level] = dict(environment=name,first=seeds.start,last=seeds.stop-1,
                                  **summarize(rows))
            print(level,summary[level]["comparison"]["expert"],summary[level]["delay"])
    (OUT/"summary.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
