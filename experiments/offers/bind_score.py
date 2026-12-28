"""Report all arms, keeping goal fingerprints and utterances out of public files."""
import csv
from collections import Counter
from statistics import mean

from .score import OUT, pair, paired_ci
from .prepare import UPSTREAM

COLUMNS = ("success","complete","book","recall","turns","lookups","done")


def compare(a,b):
    diff = pair(a,b)
    return dict(n=len(a),hits=sum(r["success"] for r in a),
                reference=sum(r["success"] for r in b),**diff)


def summarize(arm,base):
    gaps = [g for row in arm for g in row["gaps"]]
    counts = Counter(len(r["gaps"]) for r in arm)
    result = dict(total={k:sum(r[k] for r in arm) for k in COLUMNS if k not in ("book","recall")},
                  triggers=len(gaps),gaps=dict(sorted(Counter(gaps).items())),
                  per_dialogue=dict(sorted(counts.items())),vs_official=compare(arm,base))
    for k in ("book","recall"):
        values = [r[k] for r in arm if r[k] is not None]
        result[k] = dict(n=len(values),value=mean(values) if values else None)
    return result


def report(train,test,policies):
    seen = {r["goal"] for r in train}
    goals = Counter(r["goal"] for r in test)
    arms = {name:[r["arms"][name] for r in test] for name in policies}
    base, local = arms["official"], arms["local"]
    assert not any(r["gaps"] for r in base)
    assert all(x==y for x,y in zip(local,base) if not x["gaps"])
    n = len(test)
    with (OUT/"binding.csv").open("w",encoding="utf8",newline="") as sink:
        writer = csv.writer(sink,lineterminator="\n")
        writer.writerow(["seed","arm","seen",*COLUMNS,"gaps"])
        for r in test:
            for name in sorted(policies):
                a = r["arms"][name]
                writer.writerow([r["seed"],name,int(r["goal"] in seen),*(a[k] for k in COLUMNS),
                                 " ".join(map(str,a["gaps"]))])
    extra = sum((Counter(r["cost"]) for r in test),Counter())
    output = dict(n=n,revision=UPSTREAM["revision"],start=test[0]["seed"],rules=policies,
                  unique_goals=len(goals),max_multiplicity=max(goals.values()),
                  cost=dict(logical_runs=n*len(arms),runs=n+extra["runs"],
                            turns=sum(r["base"] for r in test)+extra["turns"]),
                  primary=dict(**compare(local,base),interval=paired_ci(local,base)),
                  methods={k:summarize(v,base) for k,v in arms.items()},
                  versus={k:compare(local,v) for k,v in arms.items() if k!="local"})
    subgroups = {}
    distinct = set()
    for i,(a,r) in enumerate(zip(local,test,strict=True)):
        k = r["goal"]
        groups = ["seen" if k in seen else "unseen",("none","one","multiple")[min(2,len(a["gaps"]))]]
        if k not in seen and k not in distinct:
            groups.append("first_unseen")
        distinct.add(k)
        if a["gaps"]:
            groups.append("first_gap_"+str(a["gaps"][0]))
        for group in groups:
            subgroups.setdefault(group,[]).append(i)
    output["groups"] = {k:compare([local[i] for i in ix],[base[i] for i in ix])
                        for k,ix in subgroups.items()}
    return output
