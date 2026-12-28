"""Paired inference and a small public audit table, no goals or transcripts."""
from collections import Counter
import csv
import json
from math import comb
from statistics import mean

from .identity import MODES
from .prepare import HERE, UPSTREAM
from .run import CACHE, N, START

OUT = HERE / "results"
FIELDS = ("success","complete","done","turns","book","recall","lookups","offers","reads",
          "wrong_row","wrong_value","ref","ref_bad","contact","contact_bad","after_one",
          "after_more","initial_diff","internal_differences","invalidations","changed","split",
          "vs_internal","vs_sticky","gap","write","post_terminal","internal_read_diff",
          "internal_reply_diff","fields","missing_target","unknown","unattributed")


def pair(a,b,field="success"):
    changes = [r[field]-s[field] for r,s in zip(a,b,strict=True)]
    good,bad = changes.count(1),changes.count(-1)
    count = good+bad
    p = min(1.,2*sum(comb(count,i) for i in range(min(good,bad)+1))/2**count)
    return dict(repairs=good,harms=bad,delta=mean(changes),exact_p=p)


def paired_ci(a,b):
    import numpy as np
    change = np.array([r["success"]-s["success"] for r,s in zip(a,b,strict=True)])
    rng = np.random.default_rng(413)
    sample = np.concatenate([rng.choice(change,size=(500,len(change))).mean(axis=1)
                             for _ in range(20)])
    return np.quantile(sample,[.025,.975]).tolist()


def compact(row):
    out = {k:row.get(k,0) for k in FIELDS}
    out["no_mismatch"] = int(not out["wrong_value"])
    out["joint"] = out["success"]*out["no_mismatch"]
    return out


def summarize(rows):
    totals = {f:sum(r[f] for r in rows) for f in FIELDS if f not in ("book","recall")}
    summary = dict(n=len(rows), totals=totals)
    for k in ("book","recall"):
        values = [r[k] for r in rows if r[k] is not None]
        summary[k] = dict(n=len(values),value=mean(values) if values else None)
    for key in ("split","reads","wrong_value","wrong_row","internal_differences",
                "after_more","ref_bad","contact_bad","vs_internal","vs_sticky",
                "internal_read_diff","internal_reply_diff"):
        summary["episodes_"+key] = sum(bool(r[key]) for r in rows)
    summary["joint_success"] = sum(r["joint"] for r in rows)
    return summary


def score():
    batches = []
    for i in range(START,START+N,16):
        batch = json.loads((CACHE/f"{i}.json").read_text(encoding="utf8"))
        assert [r[0] for r in batch] == list(range(i,i+16))
        batches.extend(batch)
    assert len(batches)==N
    data = {m:[] for m in (*MODES,"erased","cleared")}
    goal_counts = Counter()
    OUT.mkdir(exist_ok=True)
    with (OUT/"episodes.csv").open("w",encoding="utf8",newline="") as sink:
        wr = csv.writer(sink,lineterminator="\n")
        wr.writerow(["seed","arm",*FIELDS])
        for seed,goal,arms in batches:
            goal_counts[goal] += 1
            assert ("erased" in arms) == bool(arms["spoken"]["split"])
            for m in data:
                if m not in arms:
                    assert m in ("erased","cleared") and not arms["spoken"]["split"]
                    data[m].append(data["spoken"][-1])
                    continue
                r = compact(arms[m])
                assert r["wrong_value"] <= r["wrong_row"] <= r["reads"]
                assert r["ref_bad"] <= r["ref"] and r["contact_bad"] <= r["contact"]
                data[m].append(r)
                wr.writerow([seed,m,*(r[k] for k in FIELDS)])
    spoken, base = data["spoken"], data["official"]
    assert not any(r["wrong_row"] or r["initial_diff"] for r in spoken)
    report = dict(revision=UPSTREAM["revision"],start=START,seeds=N,unique_goals=len(goal_counts),
                  largest_group=max(goal_counts.values()),methods={},comparisons={})
    for m in MODES:
        report["methods"][m] = summarize(data[m])
    for m in (*MODES,"erased","cleared"):
        if m != "spoken":
            report["comparisons"][m] = dict(primary=pair(spoken,data[m]),
                                             joint_descriptive=pair(spoken,data[m],"joint"))
    report["comparisons"]["official"]["primary"]["interval"] = paired_ci(spoken,base)
    actual = [r for r in spoken if r["split"]]
    report["erased_runs"] = len(actual)
    report["first_gap"] = dict(sorted(Counter(r["gap"] for r in actual).items()))
    report["runs"] = len(MODES)*N+2*len(actual)
    report["turns"] = sum(r["turns"] for m in MODES for r in data[m])+sum(
        alt["turns"] for m in ("erased","cleared") for r,alt in zip(spoken,data[m]) if r["split"])
    report["erased_action_changes"] = sum(bool(alt["split"]) for r,alt in zip(spoken,data["erased"]) if r["split"])
    report["strata"] = {}
    for g in (0,1,2):
        indices = [i for i,r in enumerate(spoken) if min(r["gap"],2)==g]
        if not indices:
            continue
        sub = [spoken[i] for i in indices]
        report["strata"][g] = dict(n=len(indices),
            versus_original=pair(sub,[base[i] for i in indices]),
            versus_erasure=pair(sub,[data["erased"][i] for i in indices]))
    (OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    return report


if __name__ == "__main__":
    result = score()
    print(result["comparisons"]["official"])
    for m,s in result["methods"].items():
        print(m,s["totals"]["success"],s["joint_success"],s["episodes_wrong_value"])
