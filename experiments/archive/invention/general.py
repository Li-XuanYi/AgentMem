"""All identifiable 3+3 heads on heterogeneous old decoders, optimal inverse per head."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
from itertools import combinations
from pathlib import Path
import runpy
import numpy as np

solve = runpy.run_path(str(Path(__file__).with_name("carrier-rate.py")))["solve"]
N, WORLDS, REPS, COUNT = 6, 64, 48, 256
SEED = 192011


def entropy(z):
    # Maximum-entropy feasible average occupancy, exponential family.
    lo, hi = -1024., 1024.
    for _ in range(60):
        t = (lo+hi)/2
        p = np.exp(t*z - np.max(t*z))
        p /= p.sum()
        if p@z < .5:
            lo = t
        else:
            hi = t
    assert abs(p@z-.5) < 1e-10
    return float(-p@np.log(p))


def test(z, sol, data):
    # Same vertex order as carrier-rate.py, no coincident old probabilities.
    V = []
    for i, v in enumerate(z):
        for j, u in enumerate(z):
            if v < .5 < u:
                p = np.zeros(len(z))
                p[i], p[j] = (u-.5)/(u-v), (.5-v)/(u-v)
                V.append(p)
    V = np.array(V)
    assert np.allclose(V@z, .5)
    H = np.array([V[ids] for ids, _ in sol["mixture"]])
    f, x, order, r, coin, act, payoff = data
    table = np.searchsorted(np.cumsum([a for _,a in sol["mixture"]]), r)
    T = H[table[:,None], order, :]
    row = np.arange(len(x))
    p = T[row, x, :]
    s = (coin[:,None] > p.cumsum(axis=1)).sum(axis=1)
    o = act < z[s]
    target = f[np.arange(len(x))//COUNT, x]
    # Independent fair trial action has already been folded into signed feedback.
    y = np.where(2*payoff < 1 + target*(.45 + .35*(2*o-1)), 1., -1.)
    # Only version, code, signed delayed outcome enter the decoder.
    P = T[row,:,s]
    a = np.asarray(sol["direction"])
    gain = ((1-z[s])*a[0]+z[s]*a[1])*(N-1)/sol["b"]
    receipt = (P/P.mean(axis=1,keepdims=True)-1)*(gain*y)[:,None]
    w = receipt.reshape(REPS,COUNT,N).mean(axis=1)
    # Recover the unknown balanced subset by maximizing empirical credit.
    pred = -np.ones_like(f)
    pred[np.arange(REPS)[:,None],np.argsort(w,axis=1)[:,N//2:]]=1
    corr = (f*pred).mean(axis=1)
    err = (w*f).sum(axis=1)-.45
    return dict(expected_success=float((.5+.225*corr).mean()),
                exact=float(np.mean(corr>.999)),mse=float(np.mean(err**2)),
                mean_error=float(err.mean()))


def world(seed):
    rng = np.random.default_rng([SEED,seed])
    # Distinct, dispersed Bernoulli parameters, three per side of 1/2.
    z = np.concatenate([np.sort(rng.uniform(.02,.38,3)) + .05*np.arange(3),
                        np.sort(rng.uniform(.52,.88,3)) + .05*np.arange(3)])
    f = np.where(rng.random((REPS,N)).argsort(axis=1)<N//2,1,-1)
    size = REPS*COUNT
    data = (f, rng.integers(N,size=size), rng.random((size,N)).argsort(axis=1),
            *rng.random((4,size)))
    options = []
    allsol = {}
    for subs in combinations(range(1,6),2):
        sets = [sorted([0,*subs]),sorted(set(range(1,6))-set(subs))]
        if any(not z[u].min()<.5<z[u].max() for u in sets):
            continue
        check = []
        for ids in sets:
            t = z[ids]
            sol = solve(t,.5,N)
            assert sol["identifiable"]
            allsol[tuple(ids)] = sol
            check.append(dict(ids=ids, risk=sol["risk"], entropy=entropy(t),
                              gap=float(np.diff(t).min()), **test(t,sol,data)))
        options.append(dict(parts=check, risk=max(p["risk"] for p in check),
            entropy=min(p["entropy"] for p in check),gap=min(p["gap"] for p in check),
            success=float(np.mean([p["expected_success"] for p in check])),
            worse_success=min(p["expected_success"] for p in check),
            exact=float(np.mean([p["exact"] for p in check]))))
    assert len(options)==9
    # When a simple heuristic ties, average all maximizing layouts.
    values = {key:np.array([p[key] for p in options]) for key in options[0] if key!="parts"}
    order = np.argsort(values["risk"])
    best = values["risk"][order[0]]
    chosen = dict(optimized=order[:1], uniform=np.arange(len(options)),
                  max_entropy=np.flatnonzero(values["entropy"]>=values["entropy"].max()-1e-10),
                  max_spacing=np.flatnonzero(values["gap"]>=values["gap"].max()-1e-10),
                  worst=order[-1:])
    scores = {name:dict(indices=ids.tolist(),ratio=float(values["risk"][ids].mean()/best),
                 **{k:float(values[k][ids].mean()) for k in ["risk","success","worse_success","exact"]})
                 for name, ids in chosen.items()}
    return dict(world=seed, decoder=z.tolist(), options=options,scores=scores,
       max_error=max(p["max_moment_error"] for p in allsol.values()),
       max_risk_error=max(p["max_conditional_risk_error"] for p in allsol.values()),
       solutions=list(allsol.values()) if seed==0 else [])


def run():
    out = [world(i) for i in range(WORLDS)]
    def vector(name,k):
        return np.array([a["scores"][name][k] for a in out])
    summary = {}
    for name in out[0]["scores"]:
        diff=vector("optimized","success")-vector(name,"success")
        ratios=vector(name,"ratio")
        summary[name]=dict(ratio_median=float(np.median(ratios)),
                           ratio_q25_q75=np.quantile(ratios,[.25,.75]).tolist(),
                           success=float(vector(name,"success").mean()),
                           worse_success=float(vector(name,"worse_success").mean()),
                           exact=float(vector(name,"exact").mean()),
                           pair_gap=float(diff.mean()),pair_se=float(diff.std(ddof=1)/np.sqrt(WORLDS)),
                           success_losses=int((diff < -1e-10).sum()),
                           risk_ties=int((ratios <= 1+1e-8).sum()))
    record=dict(seed=SEED,worlds=WORLDS,n=N,reps=REPS,receipts_per_class=COUNT,
                max_error=max(w["max_error"] for w in out),max_risk_error=max(w["max_risk_error"] for w in out),
                summary=summary,details=out)
    Path(__file__).with_suffix(".json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))
    print(record["max_error"],record["max_risk_error"])
    print(out[0]["decoder"])
    for key in ("optimized","worst"):
        sel=out[0]["options"][out[0]["scores"][key]["indices"][0]]
        print(key, sel)


if __name__=="__main__":
    run()
