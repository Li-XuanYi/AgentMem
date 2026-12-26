"""Match validation calls exactly, not wall-clock time or FLOPs.
Per key, use independent Bernoulli trajectories, with REINFORCE and a
leave-one-replica-out baseline. The direct p-uniform approach optimizes J_2p.
"""
import json
from pathlib import Path
from random import Random
from stateful import stream, update, gate, evaluate, np


def train(data, seed, direct, budget, epochs=24):
    theta = np.zeros(6)
    shuffle, coins = Random(seed+11), Random(seed+93)
    data = list(data)
    steps = len(data)*epochs
    replicas, extra = divmod(budget, steps)
    plus = set(Random(seed+291).sample(range(steps),extra))
    used = 0
    draws = 0
    for epoch in range(epochs):
        shuffle.shuffle(data)
        grad = np.zeros_like(theta)
        cells = {}
        for t,(key,truth,y,f) in enumerate(data):
            if key not in cells:
                cells[key] = [[(-1,0), coins.random() if direct else 1., np.zeros(6)]
                              for _ in range(replicas+int(extra>0))]
            tracks = cells[key]
            k = replicas + int(epoch*len(data)+t in plus)
            values = [int(s[0]==truth) for s,p,z in tracks[:k]]
            used += k
            total = sum(values)
            for i,(s,p,z) in enumerate(tracks):
                if i < k:
                    adv = (k*values[i]-total)/(k-1)
                    grad += (adv/k)*z
                if coins.random() >= p:
                    continue
                q,x = gate(theta,s,y,f)
                accepted = coins.random() < q
                z += (accepted-q)*x
                draws += 1
                if accepted:
                    tracks[i][0] = update(s,y)
        if direct:
            grad *= 2
        theta += .32*grad/max(1.,np.linalg.norm(grad))
        theta = np.clip(theta,-6,6)
    assert used==budget
    return theta, draws


def run():
    ref = json.loads(Path(__file__).with_name("stateful.json").read_text(encoding="utf-8"))
    trials = []
    for r in ref["runs"]:
        seed, budget = r["seed"], r["train_reads"]["dense"]
        dev, test = stream("image",seed)
        methods = {mode:train(dev,seed,mode=="direct",budget) for mode in ("direct","full")}
        params = {key:v[0] for key,v in methods.items()}
        trial = {"seed":seed, "reads_each":budget, "gate_draws":{k:v[1] for k,v in methods.items()}}
        for d,source in [("image",test),("wine",stream("table",seed)[1]),("iris",stream("iris",seed)[1])]:
            stats = evaluate(source,params,seed)
            assert np.allclose(stats["confidence"],r[d]["confidence"])
            trial[d] = {"dense":r[d]["dense"],"uniform":r[d]["uniform"],"wrong":r[d]["wrong"],**stats}
        trials.append(trial)
    summary = {}
    for d in ("image","wine","iris"):
        summary[d] = {}
        rows = [trial[d] for trial in trials]
        for method in rows[0]:
            a = np.array([r[method] for r in rows])
            diff = np.array([r["dense"][0] for r in rows])-a[:,0]
            summary[d][method] = np.round([*a.mean(axis=0),diff.mean(),diff.std(ddof=1),
                                           int(sum(diff>1e-10)),diff.min(),diff.max()],7).tolist()
    report = json.dumps({"columns":["acc","admissions","dense_delta","delta_sd","dense_wins","min","max"],
                         "mean_reads":np.mean([x["reads_each"] for x in trials]),
                         "summary":summary,"runs":trials},indent=2)
    Path(__file__).with_suffix(".json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__=="__main__":
    run()
