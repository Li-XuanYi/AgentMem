"""Exploratory rerun on speaker-prefixed reranker logits, unchanged features and log RNG."""
import argparse
import numpy as np

from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from .features import BASE, ROOT, owners, build
from .run import RESULTS, SEED, simulate
from . import model as m


def corpus():
    if checksum(ROOT/"named.npy") != read(ROOT/"named.json")["digest"]:
        raise ValueError("unexpected speaker scores")
    logits = np.load(ROOT/"named.npy",allow_pickle=False)
    rows = read(BASE/"pool.json", read(BASE/"pool_stats.json")["digest"])["train"]
    packets = read(BASE/"packets.json",read(BASE/"encoding.json")["files"]["packets.json"])["train"]
    out = []
    for g,(source,packet) in enumerate(zip(owners(),packets,strict=True)):
        for q in packet["queries"]:
            i = len(out)
            out.append(dict(group=g,**build(source,packet,q,rows[i],logits[i])))
    return {k:np.asarray([r[k] for r in out]) for k in out[0]},packets


def predict_named(data,seed,cost):
    from .check import choices
    ids,g,x,p,z = (data[key] for key in ("ids","group","x","p","z"))
    mask,y = simulate(ids,seed)["mixed"]
    pred = {k:data[k] for k in ("cross","speaker")}
    budget = cost[:,:5].sum(1)+4
    for fold in range(10):
        use = g==fold
        train = ~use
        params = m.fit_moments(x[train],p[train],mask[train],y[train])
        scores = m.moment_scores(params,x[use],p[use])
        for name, mode in (("B","pair"),("point","point")):
            theta = m.fit_latent(x[train],p[train],z[train],mask[train],y[train],mode)
            scores[name] = m.latent_scores(theta,x[use],p[use],z[use],mode)
        u,v = scores["B"]
        scores["marginal"] = u + v @ m.INCIDENCE,None
        scores["speaker"] = (x[use,:,6] - np.arange(10)/100),None
        limited = choices(scores,5,cost[use],budget[use])
        for key,terms in scores.items():
            if key != "speaker":
                picks = m.optimize(*terms)
                pred.setdefault(key,np.full((len(g),5),-1,int))[use] = np.take_along_axis(
                    ids[use],picks,axis=1)
            pred.setdefault("cap_"+key,np.full((len(g),5),-1,int))[use] = np.take_along_axis(
                ids[use],limited[key],axis=1)
    for a in pred.values():
        if np.any(a<0) or np.any(np.diff(np.sort(a,axis=1),axis=1)==0):
            raise ValueError("missing or duplicate predictions")
    path = ROOT/f"limited_{seed}.npz"
    # If saved, cross-check the uncapped rerun against the original fit.
    first = ROOT/f"rebase_{seed}.npz"
    if first.is_file():
        with np.load(first) as old:
            for key in old.files:
                if not np.array_equal(pred[key], old[key]):
                    raise ValueError("rerun changed original predictions")
    np.savez(path, **pred)
    return dict(digest=checksum(path),successes=int(y.sum()),records=int(mask.sum()))


def score(data,packets):
    from .evaluate import _locomo,compare
    from .check import references,report
    refs = references(data)
    rows = {}
    for seed,entry in read(ROOT/"limited.json").items():
        f = ROOT/f"limited_{seed}.npz"
        if checksum(f)!=entry["digest"]:
            raise ValueError("changed order file")
        with np.load(f) as blob:
            pred = dict(blob)
        actions = {k:(data["ids"][:,None,:]==v[:,:,None]).argmax(2) for k,v in pred.items()}
        records = report(data,refs,actions)
        short = report(data,refs,actions,True)
        if any(v["over"] for k,v in records.items() if k.startswith("cap_")):
            raise ValueError("record budget exceeded")
        if int(seed)==SEED:
            details = _locomo(pred,data["ids"],packets)
            for k in actions:
                if not np.isclose(details["methods"][k]["macro"],records[k]["macro"]):
                    raise ValueError("author score mismatch")
            details["comparisons"] = {k:compare(details["folds"],"B",k)
                                      for k in ("point","speaker","direct","marginal")}
        rows[seed] = dict(log=entry,records=records,prefix=short)
    save(RESULTS/"rebase.json",dict(primary=details,logs=rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["predict","score"])
    args = parser.parse_args()
    data,packets = corpus()
    if args.phase=="predict":
        logs = {}
        costs = np.asarray([[len(packets[i]["docs"][j].encode()) for j in ids]
                            for i,ids in zip(data["group"],data["ids"],strict=True)])
        for seed in range(SEED,SEED+10):
            logs[seed] = predict_named(data,seed,costs)
            print(seed,"saved",flush=True)
        save(ROOT/"limited.json",logs)
    else:
        score(data,packets)
