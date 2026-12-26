"""Three-domain, label-supervised stream experiment on bundled sklearn public data.
Inputs are classifiers' noisy proposals, not labels. No LLM or private data is used.
"""
import os
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
from random import Random
import json
import numpy as np
from sklearn.datasets import load_digits, load_wine, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from cap_credit import CapPath


def stream(domain, seed):
    X, y = (load_digits if domain == "image" else (load_iris if domain=="iris" else load_wine))(return_X_y=True)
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



def gate(theta, s, candidate, f):
    # No task labels or future evidence. The last features depend on the branch.
    occupied = int(s[0] != -1)
    x = np.array([*f, occupied, int(s[0] == candidate), int(s[1] > 1)])
    return 1/(1+np.exp(-theta.dot(x))), x


def learn(data, mode, seed, epochs=24, cap=6, K=2):
    theta = np.zeros(6)
    shuffle, gate_rng, coins = (Random(seed+i) for i in (11,22,33))
    data = list(data)
    counts = Counter(e[0] for e in data)
    reads = 0
    for epoch in range(epochs):
        shuffle.shuffle(data)
        cells = {k:[CapPath((-1,0),n,cap,coins) for _ in range(K)]
                 for k,n in counts.items()}
        grad = np.zeros_like(theta)
        for t,(key,truth,y,f) in enumerate(data):
            eta = gate_rng.random()
            cache = {}
            def decision(s):
                if s not in cache:
                    q,x = gate(theta,s,y,f)
                    cache[s] = ((update(s,y) if eta<q else s), tuple((1-q)*x))
                return cache[s]
            # "wrong" deliberately uses the endpoint's score, even when it rejects.
            endpoint_tag = (t,decision(cells[key][0].full)[1])
            for b in cells[key]:
                scores = {s:float(s[0] == truth) for s in b.path.states}
                reads += len(scores)
                credit = b.credit(scores.__getitem__)
                for rank, tag in zip(b.path.cuts, b.path.tags):
                    m = credit[tag]
                    if not m:
                        continue
                    if mode=="dense":
                        # E[2U | revealed local ordinal and previous splits].
                        m *= 2*(b.offset+(b.blocks*b.k+1)*(rank+1)/(b.seen+1))/(b.root*b.k+1)
                    grad += (m/K)*np.array(tag[1])
                b.add(lambda s:decision(s)[0], endpoint_tag,
                      None if mode=="wrong" else lambda s:(t,decision(s)[1]))
        theta += .32*grad/max(1.,np.linalg.norm(grad))
        theta = np.clip(theta, -6,6)
    return theta,reads


def evaluate(batch, trained, seed):
    out = {}
    plans = list(trained)+["all","strong","confidence","first"]
    answer = {m:[] for m in plans}
    for r in range(10):
        rng = Random(313*seed + r)
        events = list(batch)
        rng.shuffle(events)
        uniforms = [rng.random() for _ in events]
        for m in plans:
            mem = {}
            hits = writes = 0
            for (key,z,y,f),u in zip(events,uniforms):
                s = mem.get(key,(-1,0))
                hits += int(s[0]==z)
                p = gate(trained[m],s,y,f)[0] if m in trained else {
                    "all":1., "strong":f[1]>0, "confidence":f[2]>=.6, "first":s[0]<0}[m]
                if u<p:
                    mem[key] = update(s,y)
                    writes += 1
            answer[m].append([hits/len(events),writes/len(events)])
    return {m:list(np.mean(v,axis=0)) for m,v in answer.items()}


from collections import Counter
def run():
    rows = []
    for seed in range(10,20):
        develop, images = stream("image",seed)
        stats = {k:learn(develop,k,seed) for k in ("uniform","wrong","dense")}
        params = {k:v[0] for k,v in stats.items()}
        rows.append({"seed":seed, "train_reads":{k:v[1] for k,v in stats.items()},
                     **{d:evaluate(test,params,seed) for d,test in [
                         ("image",images),("wine",stream("table",seed)[1]),
                         ("iris",stream("iris",seed)[1])]}})
    out = {}
    for d in ("image","wine","iris"):
        out[d] = {}
        for m in rows[0][d]:
            y = np.array([r[d][m] for r in rows])
            ref = np.array([r[d]["uniform"] for r in rows])
            out[d][m] = list(np.round([*np.mean(y,axis=0),
                                       np.mean(ref[:,0]-y[:,0])],6))
    report = json.dumps({"columns":["accuracy","admissions","uniform_minus_method"],
                         "summary":out,"runs":rows},indent=2)
    Path(__file__).with_suffix(".json").write_text(report + "\n", encoding="utf-8")
    print(report)

if __name__=="__main__":
    run()
