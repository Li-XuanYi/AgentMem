"""A matched-read test of the single representation. Grid fixed before training.
Reuse a conditional mask's terminal reward with leave-one-out baselines.
"""
from stateful import stream, update, gate, evaluate, np
from mask_memory import MaskMemory
from random import Random
from pathlib import Path
import json


def learn(data,seed,budget,alpha,epochs=24):
    theta=np.zeros(6)
    shuffle,coins,public=Random(seed+11),Random(seed+93),Random(seed+208)
    data=list(data)
    steps=len(data)*epochs
    replicas,extra=divmod(budget,steps)
    plus=set(Random(seed+291).sample(range(steps),extra))
    used=0
    nzero=0
    for epoch in range(epochs):
        shuffle.shuffle(data)
        grad=np.zeros_like(theta)
        cells={}
        for t,(key,truth,y,f) in enumerate(data):
            if key not in cells:
                cells[key]=[MaskMemory((-1,0),public.getrandbits(64),(1,2,4,8,16,32,64),6)
                            for _ in range(replicas+int(extra>0))]
            tracks=cells[key]
            k=replicas+int(epoch*len(data)+t in plus)
            tickets=[b.snapshot(lambda s:int(s[0]==truth)) for b in tracks[:k]]
            hits=sum(r[4] for r in tickets)
            used+=k
            for ticket in tickets:
                adv=(k*ticket[4]-hits)/(k-1)
                g=MaskMemory.gradient(ticket,alpha,lambda obs:adv)
                nzero+=int(not np.any(g))
                grad+=g/k
            def opportunity(s):
                q,x=gate(theta,s,y,f)
                accepted=coins.random()<q
                return (update(s,y) if accepted else s),(accepted-q)*x
            for b in tracks:
                b.add(opportunity)
        theta+=.32*grad/max(1.,np.linalg.norm(grad))
        theta=np.clip(theta,-6,6)
    assert used==budget
    return theta,nzero/used


def run():
    ref=json.loads(Path(__file__).with_name("matched.json").read_text(encoding="utf-8"))
    trials=[]
    for r in ref["runs"]:
        seed,budget=r["seed"],r["reads_each"]
        dev,test=stream("image",seed)
        model,zero=learn(dev,seed,budget,2)
        trial={"seed":seed,"reads_each":budget,"zero_gradient_fraction":zero}
        for d,source in [("image",test),("wine",stream("table",seed)[1]),("iris",stream("iris",seed)[1])]:
            stats=evaluate(source,{"mask":model},seed)
            assert np.allclose(stats["confidence"],r[d]["confidence"])
            trial[d]={"mask":stats["mask"],**r[d]}
        trials.append(trial)
    summary={}
    for d in ("image","wine","iris"):
        rows=[trial[d] for trial in trials]
        summary[d]={}
        for method in ("mask","dense","direct","full","confidence"):
            a=np.array([r[method] for r in rows])
            diff=np.array([r["mask"][0] for r in rows])-a[:,0]
            summary[d][method]=np.round([*a.mean(axis=0),diff.mean(),diff.std(ddof=1),
                                          int(sum(diff>1e-10))],7).tolist()
    print(json.dumps({"columns":["acc","admissions","mask_delta","delta_sd","mask_wins"],
                      "zero_gradient_fraction":np.mean([t["zero_gradient_fraction"] for t in trials]),
                      "summary":summary,"runs":trials},indent=2))


if __name__=="__main__":
    run()
