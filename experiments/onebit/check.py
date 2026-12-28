"""Post hoc, frozen-model checks across read lengths and delivery budgets."""
import argparse

import numpy as np
from scipy.special import softmax

from experiments.exchange import native
from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from . import model as m
from .features import BASE, ROOT, inputs, owners
from .run import RESULTS, SEED, simulate


def without_matching(x, p):
    x, p = x.copy(), p.copy()
    x[:, :, [6,11,12,15,16,17]] = 0
    p[:, :, [4,5]] = 0
    return x,p


def values(terms, one, two):
    u, v = terms
    if v is None:
        return u @ one.T
    return u @ one.T + v @ two.T


def choices(scores, k, lengths=None, budget=None):
    picks, one, two = m.menu(k)
    ok = None if lengths is None else lengths @ one.T + k-1 <= budget[:,None]
    result = {}
    for name, terms in scores.items():
        if name == "contrast":
            delta = np.log(values(terms[0], one, two)) - np.log(values(terms[1], one, two))
            utility = np.log(values(scores["cross"], one, two)) + delta
        else:
            utility = values(terms, one, two)
        if ok is not None:
            utility = np.where(ok, utility, -np.inf)
        result[name] = picks[utility.argmax(1)]
    if ok is not None and not ok.any(1).all():
        raise AssertionError("original slate should fit")
    return result


def collect(data, seed):
    file = ROOT/f"{seed}_params.npz"
    if checksum(file) != read(ROOT/f"{seed}.json")["digests"]["params"]:
        raise ValueError("unexpected parameter file")
    params = np.load(file, allow_pickle=False)
    x,p,z,ids,g = (data[key] for key in ("x","p","z","ids","group"))
    out = {}
    if seed == SEED:
        mask,y = simulate(ids, seed)["mixed"]
        ex,ep = without_matching(x,p)
    for f in range(10):
        test = g == f
        train = ~test
        args = x[test],p[test],z[test]
        scores = {}
        for name in ("B","point","fixed5"):
            w = params[f"{f}_{name}"]
            mode = "point" if name == "point" else "pair"
            scores[name] = m.latent_scores(w, *args, mode)
        u,v = scores["B"]
        scores["marginal"] = u+v @ m.INCIDENCE,None
        scores["cross"] = softmax(z[test],axis=1),None
        scores["speaker"] = (x[test,:,6] - np.arange(10)/100),None
        if seed == SEED:
            fit = m.fit_moments(x[train],p[train],mask[train],y[train])
            scores.update(m.moment_scores(fit,*args[:2]))
            for name,xx,pp,mode in (("erased",ex,ep,"pair"),
                                     ("only_name",x[:,:,[6]],p,"point")):
                w = m.fit_latent(xx[train],pp[train],z[train],mask[train],y[train],mode)
                scores[name] = m.latent_scores(w, xx[test],pp[test],z[test],mode)
            scores["counter"] = m.latent_scores(params[f"{f}_B"],ex[test],ep[test],z[test],"pair")
        for name, (item,pair) in scores.items():
            if name not in out:
                out[name] = np.zeros_like(z),None if pair is None else np.zeros(p.shape[:2])
            out[name][0][test] = item
            if pair is not None:
                out[name][1][test] = pair
    if "counter" in out:
        out["contrast"] = out["B"],out.pop("counter")
    return out


def references(data):
    train = read(BASE/"packets.json")["train"]
    costs = np.zeros_like(data["ids"])
    labels = np.zeros_like(costs)
    denom = np.zeros(len(costs),int)
    for i,(names,ev,gold) in enumerate(sum(native.original(),[])):
        raw = train[data["group"][i]]["docs"]
        costs[i] = [len(raw[j].encode()) for j in data["ids"][i]]
        labels[i] = [ev.count(names[j]) for j in data["ids"][i]]
        denom[i] = len(ev)
    return labels,denom,costs


def report(data, refs, actions, truncate=False):
    labels,denom,costs = refs
    cap = costs[:,:5].sum(1)+4
    group = data["group"]
    result = {}
    for name, pos in actions.items():
        size = np.take_along_axis(costs,pos,axis=1)+1
        use = size.cumsum(1)-1<=cap[:,None] if truncate else np.ones_like(size,bool)
        shown = (use*size).sum(1)-1
        hits = np.take_along_axis(labels,pos,axis=1)
        recall = (use*hits).sum(1)/denom
        macro = np.mean([recall[group==j].mean() for j in range(10)])
        result[name] = dict(correct=int((recall==1).sum()),macro=float(macro),
                            mean_count=float(use.sum(1).mean()),mean_bytes=float(shown.mean()),
                            over=int((shown>cap).sum()))
    return result


def budgets():
    data,_ = inputs()
    refs = references(data)
    lengths = refs[-1]
    cap = lengths[:,:5].sum(1)+4
    results = {}
    for seed in range(SEED, SEED+10):
        scores = collect(data, seed)
        with np.load(ROOT/f"{seed}_source.npz") as f:
            baseline = dict(f)
        rows = {}
        for k in range(1,6):
            actions = choices(scores,k)
            rows[k] = report(data,refs,actions)
        for name,pos in actions.items():
            ids = np.take_along_axis(data["ids"],pos,axis=1)
            if name in baseline and not np.array_equal(np.sort(ids,axis=1),
                                                       np.sort(baseline[name],axis=1)):
                raise ValueError(f"{seed} {name} does not reproduce the frozen policy")
        if seed == SEED:
            # Original output order for the speaker heuristic differs from sorted IDs.
            actions["speaker"] = np.argmax(data["ids"][:,None,:] ==
                                            data["speaker"][:,:,None],axis=2)
            exact = choices(scores,5,lengths,cap)
            save(RESULTS/"bytes.json",dict(prefix=report(data,refs,actions,True),
                                           exact=report(data,refs,exact)))
        results[seed] = rows
        print(seed, "all budget-five sets verified",flush=True)
    save(RESULTS/"lengths.json",results)


def named():
    from .evaluate import _locomo, compare
    data,_ = inputs()
    scores = read(ROOT/"named.json")
    if checksum(ROOT/"named.npy") != scores["digest"]:
        raise ValueError("changed named score file")
    logits = np.load(ROOT/"named.npy")
    rows = read(BASE/"pool.json")["train"]
    named_ids = np.array([r["pool"] for r in rows])
    raw = np.load(BASE/"cross.npy")[:len(rows)*50].reshape(-1,50)
    ordered = np.take_along_axis(named_ids, np.argsort(-raw,kind="stable"),axis=1)
    if not np.array_equal(ordered[:,:5],data["cross"]):
        raise ValueError("ranker alignment")
    local = (named_ids[:,None,:] == data["ids"][:,:,None]).argmax(2)
    limited = np.take_along_axis(logits,local,axis=1)
    def select(ids,score):
        return np.take_along_axis(ids,np.argsort(-score,kind="stable")[:,:5],axis=1)
    pred = {k:data[k] for k in ("cross","speaker")}
    pred["name10"] = select(data["ids"],limited)
    pred["name50"] = select(named_ids,logits)
    train = read(BASE/"packets.json")["train"]
    names = owners()
    priority = []
    import re
    for i,(group,q) in enumerate((j,q) for j,p in enumerate(train) for q in p["queries"]):
        tokens = set(re.findall(r"\w+",q.casefold()))
        priority.append([int(names[group][j][0] in tokens) for j in ordered[i]])
    pred["speaker50"] = select(ordered,np.asarray(priority))
    with np.load(ROOT/f"{SEED}_source.npz") as saved:
        for key in ("A","B"):
            pred[key] = saved[key]
    report = _locomo(pred,data["ids"],train)
    comparison = {name:compare(report["folds"],"B",name)
                  for name in ("name10","name50","speaker50")}
    save(RESULTS/"named.json",dict(encoding=scores,comparisons=comparison,**report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["budgets","named"])
    args = parser.parse_args()
    (budgets if args.phase=="budgets" else named)()
