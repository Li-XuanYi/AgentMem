"""Two-domain, label-supervised stream experiment on bundled sklearn public data.
Inputs are classifiers' noisy proposals, not labels. No LLM or private data is used.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
from random import Random
import json
import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from cap_credit import CapPath


def stream(domain, seed):
    X, y = (load_digits if domain == "image" else load_wine)(return_X_y=True)
    n_classes = len(set(y))
    train, other = train_test_split(np.arange(len(y)), train_size=0.4,
                                     stratify=y, random_state=seed)
    if domain == "image":
        development, test = train_test_split(other, train_size=2/3, random_state=seed+77)
    else:
        development, test = [], other  # No tabular gate fitting or tuning
    X = StandardScaler().fit(X[train]).transform(X)
    cells = KMeans(n_clusters=2*n_classes, n_init=4, random_state=seed).fit(X[train])
    keys = cells.predict(X)
    rng = np.random.default_rng(seed+100)
    # The weak tool receives one sixth of input features. No labels are falsified.
    weak = rng.choice(X.shape[1], max(1,X.shape[1]//6), replace=False)
    strong = np.arange(X.shape[1])
    predictions = [KNeighborsClassifier(n_neighbors=5).fit(X[train][:,f],y[train])
                   .predict_proba(X[:,f]) for f in (weak,strong)]
    source = rng.integers(2, size=len(y))
    def examples(ids):
        out = []
        for i in ids:
            j = source[i]
            pred = predictions[j][i]
            features = np.array([1., 2*j-1., 2*max(pred)-1.])
            out.append((int(keys[i]),int(y[i]),int(pred.argmax()),features))
        return out
    return examples(development), examples(test)


def update(s, y):
    if s[0] == y:
        return (y,2)
    if s[1] == 2:
        return (s[0],1)
    return (y,1)


def learn(examples, mode, seed, epochs=30, cap=6, paths=2):
    """Each key has an independent memory cell, no shared budget eviction.
    A query reads just its own cell, so unrelated interventions are null players.
    """
    theta = np.zeros(3)
    rng_order, rng_gate, coins = (Random(seed+i) for i in (11,22,33))
    trajectory = list(examples)
    maxcuts, origins, n_queries, nonzero = 0, [], 0, 0
    n_keys = sorted({e[0] for e in trajectory})
    counts = {k: sum(x[0]==k for x in trajectory) for k in n_keys}
    for ep in range(epochs):
        rng_order.shuffle(trajectory)
        state = {k:(-1,0) for k in n_keys}
        admitted = {k:[] for k in n_keys}
        tpaths = {k:[CapPath((-1,0),counts[k],cap,coins) for _ in range(paths)]
                  for k in n_keys} if mode == "path" else {}
        grad = np.zeros(3)
        for t,(key,label,proposed,feat) in enumerate(trajectory):
            history = admitted[key]
            # Score the old memory before generating today's update. No test feedback.
            actual = float(state[key][0] == label)
            if mode == "path":
                for engine in tpaths[key]:
                    assert engine.full == state[key]
                    lookup = {s:float(s[0]==label) for s in set(engine.path.states)}
                    n_queries += len(lookup)
                    for i,credit in engine.credit(lookup.__getitem__).items():
                        if credit:
                            nonzero += 1
                            origins.append(t-history[i][0])
                            grad += credit * history[i][2]/paths
            elif mode == "last":
                if history:
                    grad += actual * history[-1][2]
            elif mode == "suffix":
                for _, _, weight in history:
                    grad += actual * weight
            elif mode == "leave_one_out":
                for i, (_, _, weight) in enumerate(history):
                    alt = (-1,0)
                    for j, (_, cand, _) in enumerate(history):
                        if i!=j and cand is not None:
                            alt = update(alt, cand)
                    grad += (actual - (alt[0]==label)) * weight
            q = 1/(1+np.exp(-theta.dot(feat)))
            admitted_now = rng_gate.random() < q
            # "suffix" and LOO include both rejection and acceptance in the
            # likelihood-ratio gradient. A rejected event contributes zero to LOO.
            tag = len(history)
            history.append((t,proposed if admitted_now else None,(float(admitted_now)-q)*feat))
            if admitted_now:
                state[key] = update(state[key],proposed)
                for engine in tpaths.get(key,()):
                    engine.add(lambda s:update(s,proposed),tag)
                    maxcuts = max(maxcuts, engine.peak)
            elif mode == "last":
                history.pop()
        # Freeze parameters over the whole stream; same normalized update for all.
        theta += .32*grad/max(1.,np.linalg.norm(grad))
        theta = np.clip(theta, -6., 6.)
    return theta,dict(maxcuts=maxcuts, queries=n_queries,
                      lag_median=float(np.median(origins)) if origins else 0,
                      lag_p90=float(np.quantile(origins,.9)) if origins else 0)


def evaluate(events, model, seed):
    scores, writes = [], []
    for rep in range(12):
        rng = Random(9000*seed+rep)
        batch = list(events)
        rng.shuffle(batch)
        bank = {}
        right = seen = count = 0
        for key, truth, y, feat in batch:
            s = bank.get(key,(-1,0))
            # Denominator includes cold-start misses and skipped writes.
            right += int(s[0] == truth)
            seen += 1
            if isinstance(model, str):
                p = {"all":1., "strong":float(feat[1]>0),
                     "confidence":float(feat[2]>=.6), "random":.5}[model]
            else:
                p = 1/(1+np.exp(-model.dot(feat)))
            if rng.random()<p:
                bank[key] = update(s,y)
                count += 1
        scores.append(right/seen)
        writes.append(count/seen)
    return np.mean(scores),np.mean(writes)


def run():
    rows = []
    for seed in range(10):
        examples, image = stream("image", seed)
        _, table = stream("table", seed)
        models = {m:m for m in ["all","random","strong","confidence"]}
        for method in ["path","last","suffix","leave_one_out"]:
            models[method],stat = learn(examples, method, seed)
            if method=="path":
                diag=stat
        rows.append({"seed":seed,"path":diag,
                     **{name:{m:evaluate(x,model,seed) for m,model in models.items()}
                        for name,x in [("image",image),("table",table)]}})
    summary={}
    for name in ("image","table"):
        values = np.array([r[name]["path"] for r in rows])
        summary[name]={}
        for m in models:
            ref = np.array([r[name][m] for r in rows])
            diff = values[:,0]-ref[:,0]
            summary[name][m] = [round(float(x),5) for x in [*np.mean(ref,axis=0),
                                np.mean(diff),np.std(diff,ddof=1)/np.sqrt(len(rows))]]
    return {"columns":["accuracy","admit_rate","path_minus_method","paired_SE_over_seeds"],
            "summary":summary,"runs":rows}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
