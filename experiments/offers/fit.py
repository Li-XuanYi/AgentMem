"""Fit gates using only statistics from training goals."""
from collections import Counter
import random
from .reference import add, choose


def direct(rows):
    table = {}
    for r in rows:
        for w,(delta,n) in r["direct"].items():
            add(table,w,delta,n)
    return table


def cost(rows,name):
    return dict(runs=sum(r[name].get("runs",0) for r in rows),
                turns=sum(r[name].get("turns",0) for r in rows))


def fit(train):
    samples = [x for r in train for x in r["local"]]
    local, placebo = {}, {}
    permuted = [gain for _,gain in samples]
    random.Random(1987).shuffle(permuted)
    for (words,gain),noise in zip(samples,permuted,strict=True):
        for w in words:
            add(local,w,gain,1)
            add(placebo,w,noise,1)
    limit = cost(train,"single_cost")
    remaining = limit["turns"]
    cut = 0
    for row in train:
        steps = row["full_cost"].get("turns",0)
        if steps > remaining:
            break
        remaining -= steps
        cut += 1
    matched = direct(train[:cut])
    whole = direct(train)
    assert set(local) == set(whole)
    w = choose(local)
    policies = dict(official="",local=w,known="same",always="*",
                    placebo=choose(placebo),direct=choose(matched),unlimited=choose(whole))
    stats = Counter()
    for row in train:
        gains = [g for words,g in row["local"] if w in words]
        if gains:
            delta,n = row["direct"][w]
            stats.update(seeds=1,local_sum=sum(gains),whole_gain=delta,
                         unequal=int(sum(gains)!=delta),opposite=int(sum(gains)*delta<0),
                         actual_multiple=int(n>1))
            if len(gains)>1:
                stats.update(multiple=1,multi_sum=sum(gains),multi_whole=delta,
                             multi_unequal=int(sum(gains)!=delta))
    tables = dict(local=local,direct=matched,unlimited=whole,placebo=placebo)
    # Release numeric sufficient statistics, not template values or goal hashes.
    def table_summary(scores):
        word = choose(scores)
        best = scores.get(word,(0,0,0))
        return dict(words=len(scores),selected=word,score=list(best),
                    same=list(scores.get("same",(0,0,0))),
                    positive=sum(r[0]>0 for r in scores.values()),
                    tied=sorted(k for k,v in scores.items() if word and best==v))
    return dict(n=len(train),policies=policies,gate_bytes=1+len(w.encode("ascii")),
                seeds_with_candidates=sum(bool(r["local"]) for r in train),
                goals=len({r["goal"] for r in train}),local_vs_joint=stats,
                local_events=dict(total=len(samples),positive=permuted.count(1),
                                  negative=permuted.count(-1)),
                costs=dict(shared=dict(runs=len(train),turns=sum(r["base"] for r in train)),
                           local=limit,direct=cost(train[:cut],"full_cost"),
                           unlimited=cost(train,"full_cost"),prefix=cut,
                           logical_full_rules=len(train)*len(whole)),
                ranking={k:table_summary(t) for k,t in tables.items()})
