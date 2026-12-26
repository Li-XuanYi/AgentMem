"""Delayed suppression evaluation: one future action per test stream.
A source label is an exogenous type. Evaluate exact expected gain over a
uniformly nominated opportunity. No test label is used for deciding to skip.
"""
from stateful import stream,update
from decision import Retrospective,ground
from collections import Counter,defaultdict
from random import Random
import numpy as np
import json


def tasks(data,seed,repeat=10):
    # Force exchangeable held-out examples, group by key only as in stateful.
    rng=Random(367*seed)
    for _ in range(repeat):
        order=list(data)
        rng.shuffle(order)
        keyed=defaultdict(list)
        for item in order:
            keyed[item[0]].append(item)
        for items in keyed.values():
            # Fixed disjoint windows of 6 writes + 1 held-out labeled read.
            for start in range(0,len(items)-6,7):
                chunk=items[start:start+7]
                proposals=chunk[:6]
                label=chunk[-1][1]
                edits=[lambda s,y=row[2]:update(s,y) for row in proposals]
                types=[int(row[3][1]>0)*2+int(row[3][2]>=.6) for row in proposals]
                yield edits,types,label


def measure(train,seed):
    rng=Random(43*seed)
    stats={m:Counter() for m in ("all_effects","coalesced2","coalesced4","sampled2","sampled4")}
    overflow=Counter()
    counts=Counter()
    n=0
    for edits,kinds,label in tasks(train,seed):
        n+=1
        def reward(s):
            return float(s[0]==label)
        truth=ground((-1,0),edits,kinds,reward)
        stats["all_effects"].update(truth)
        for name in list(stats)[1:]:
            bank=Retrospective((-1,0),int(name[-1]),rng.getrandbits(64),name.startswith("coalesced"))
            for op,b in zip(edits,kinds):
                bank.add(op,b)
            est=bank.estimate(bank.ticket(),reward)
            stats[name].update(est)
            overflow[name]+=int(bank.overflow is not None)
            counts[name]+=len(bank.hist)
    decisions={name:[int(v[b]>0) for b in range(4)] for name,v in stats.items()}
    decisions.update({"skip_low_confidence":[1,0,1,0],"skip_weak":[1,1,0,0],"keep":[0]*4})
    return decisions,{k:overflow[k]/n for k in counts},{k:v/n for k,v in counts.items()},n


def test(data,plans,seed):
    rows=Counter()
    n=0
    best=Counter()
    for edits,kinds,label in tasks(data,seed):
        n+=1
        reward=lambda s:float(s[0]==label)
        z=ground((-1,0),edits,kinds,reward)
        best.update(z)
        s=(-1,0)
        for f in edits:
            s=f(s)
        for key,a in plans.items():
            rows[key]+=reward(s)+sum(a[k]*z[k] for k in range(4))
    rows["best_in_hindsight"]=rows["keep"]+sum(max(0,v) for v in best.values())
    return {key:x/n for key,x in rows.items()},n


def run():
    trials=[]
    for seed in range(20,40):
        train,hold=stream("image",seed)
        plans,over,live,n=measure(train,seed)
        row=dict(seed=seed,training_tasks=n,rules=plans,overflow=over,live=live)
        for d,x in [("image",hold),("wine",stream("table",seed)[1]),("iris",stream("iris",seed)[1])]:
            row[d],row[d+"_tasks"]=test(x,plans,seed)
        trials.append(row)
    summary={}
    for d in ("image","wine","iris"):
        summary[d]={}
        for name in trials[0][d]:
            vals=np.array([r[d][name] for r in trials])
            deltas=vals-np.array([r[d]["keep"] for r in trials])
            summary[d][name]=np.round([vals.mean(),deltas.mean(),deltas.std(ddof=1)],6).tolist()
    summary["overflow"]={key:np.mean([r["overflow"][key] for r in trials]) for key in trials[0]["overflow"]}
    summary["live"]={key:np.mean([r["live"][key] for r in trials]) for key in trials[0]["live"]}
    print(json.dumps({"columns":["expected_accuracy","gain_vs_keep","gain_sd"],"summary":summary,
                      "trials":trials},indent=2))


if __name__=="__main__":
    run()
