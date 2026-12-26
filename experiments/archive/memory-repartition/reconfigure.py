"""Streaming split/merge, with delayed aggregate-only labels on public image data.
One task processes a batch of future images. Keys are unsupervised clusters.
The oracle reads a full partition only in the test harness. It checks the audit
and is never used to decide a transition by the narrow method.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from functools import lru_cache
from collections import Counter
from statistics import mean,stdev
from random import Random
import json
from audit import local

D=12
PAIRS=D//2
FULL=tuple(3<<(2*j) for j in range(PAIRS))
ZERO=(0,)*10
COST=3  # points per extra slot per validation batch
DELAY=6


def update(mem,label):
    # Order-sensitive, bounded and nonlinear. This is a reference symbolic writer.
    return tuple(min(255,(7*n)//8+16*(j==label)) for j,n in enumerate(mem))


def predicted(mem):
    return mem.index(max(mem)) if any(mem) else -1


def slots(config):
    out=[]
    for i,b in enumerate(FULL):
        out.extend((b//3,2*b//3) if config>>i&1 else (b,))
    return tuple(out)


@lru_cache(maxsize=None)
def table(config,order):
    rules=[]
    for j,b in enumerate(FULL):
        outside=tuple(g for g in slots(config) if not g&b)
        rules.append(local(b//3,2*b//3,outside,order))
    return rules


def required(configs,order):
    return sorted({g for c in configs for rule in table(c,order) for row in rule for g in row})


@lru_cache(maxsize=None)
def routing(row):
    return tuple(next(g for g in row if g&(1<<key)) for key in range(D))


def classify(pred,row,items):
    keys=routing(row)
    return [pred[keys[key]]==y for key,y in items]


def audit_score(pred,row,items):
    # A single aggregate score, comprising individual hits and checks of
    # pairs of independently keyed images. Per-term scores are hidden.
    correct=classify(pred,row,items)
    return sum(correct)+2*sum(a and b for a,b in zip(correct[0::2],correct[1::2]))


def setup(seed):
    X,y=load_digits(return_X_y=True)
    train,rest=train_test_split(np.arange(len(y)),train_size=.32,stratify=y,random_state=seed)
    X=StandardScaler().fit(X[train]).transform(X)
    km=KMeans(n_clusters=D,n_init=5,random_state=seed).fit(X[train])
    labels=km.predict(X)
    rng=Random(seed+831)
    ids=list(rest)
    rng.shuffle(ids)
    return [(int(labels[i]),int(y[i])) for i in ids]


def trial(data,mode,order=2):
    bank={g:ZERO for g in BANK}
    active=0
    history=[]
    counters=Counter()
    deploy={g:ZERO for g in slots(active)}
    changes=[]
    def write(event):
        key,y=event
        for g in INDEX[key]:
            bank[g]=update(bank[g],y)
        for g in deploy:
            if g&(1<<key):
                deploy[g]=update(deploy[g],y)
        history.append(event) # diagnostic oracle only
    for item in data[:48]:
        write(item)
    # Fixed-maximum and fully shared baselines allocate their real slots immediately.
    if mode=='separate':
        active=(1<<PAIRS)-1
        deploy={g:bank[g] for g in slots(active)}
    for t in range(48,len(data)-32-1,32):
        # All score queries use immutable predictions at the read timestamp.
        support=table(active,order)
        requested={row for rule in support for row in rule}
        ticket={g:predicted(bank[g]) for row in requested for g in row}
        tests=data[t:t+16]
        delayed=data[t+16:t+16+DELAY]
        probe=data[t+16+DELAY:t+32]
        for x in delayed:
            write(x)
        values={row:audit_score(ticket,row,tests) for row in requested}
        counters['calls']+=len(values)
        counters['tasks']+=1
        counters['peak_ticket']=max(counters['peak_ticket'],len(ticket))
        # Only the validation harness uses wide predictions for comparisons.
        wide={g:ticket[g] for g in slots(active)}
        for b in FULL:
            for g in (b,b//3,2*b//3):
                wide[g]=ticket[g]
        raw=audit_score(wide,slots(active),tests)
        estimates=[]
        exact=[]
        for j,rule in enumerate(support):
            signed=sum(w*values[row] for row,w in rule.items())
            direction=-1 if active>>j&1 else 1
            gain=direction*(signed-COST)
            true=audit_score(wide,slots(active^(1<<j)),tests)-raw-direction*COST
            counters['checked']+=1
            counters['wrong']+=int(gain!=true)
            estimates.append(gain)
            exact.append(true)
        if order==2:
            assert estimates==exact
        chosen=estimates.index(max(estimates))
        if mode not in ('shared','separate') and estimates[chosen]>0:
            counters['merge' if active>>chosen&1 else 'split']+=1
            active^=1<<chosen
            current=slots(active)
            changes.append([t,chosen,active])
            counters['new']+=sum(g not in deploy for g in current)
            updated={}
            for g in current:
                if g in deploy:
                    updated[g]=deploy[g]
                elif mode=='reset':
                    updated[g]=ZERO
                elif mode=='copy':
                    updated[g]=next(v for k,v in deploy.items() if g&k)
                elif mode=='last8':
                    z=ZERO
                    for key,y in history[-8:]:
                        if g&(1<<key):
                            z=update(z,y)
                    updated[g]=z
                else:
                    updated[g]=bank[g]
            deploy=updated
        counters['slots']+=len(deploy)
        # Future-only task, no updating until after prediction.
        test_result=classify({g:predicted(z) for g,z in deploy.items()},slots(active),probe)
        counters['correct']+=sum(test_result)
        counters['total']+=len(test_result)
        for event in tests+probe:
            write(event)
        if mode=='narrow':
            for g,v in deploy.items():
                assert v==bank[g]
                if history and g in (1,3,6,12,192,768,3072,1024):
                    z=ZERO
                    for key,y in history:
                        if g&(1<<key):
                            z=update(z,y)
                    assert z==v
                    counters['replay_checks']+=1
    return {**counters,'acc':counters['correct']/counters['total'],
            'average_slots':counters['slots']/counters['tasks'],
            'transitions':changes}


BANK=required(range(1<<PAIRS),2)
BANK=sorted(set(BANK)|set(required(range(1<<PAIRS),1)))
INDEX={i:tuple(g for g in BANK if g>>i&1) for i in range(D)}


def run():
    rows=[]
    for seed in range(12):
        stream=setup(405+seed)
        a={m:trial(stream,m) for m in ('narrow','last8','copy','reset','shared','separate')}
        a['wrong_order']=trial(stream,'order1',1)
        for name in ('copy','reset','last8'):
            assert a[name]['transitions']==a['narrow']['transitions']
        rows.append(a)
    stats={}
    for name in rows[0]:
        q=[r[name] for r in rows]
        stats[name]=dict(acc=mean(x['acc'] for x in q),sd=stdev(x['acc'] for x in q),
                         slots=mean(x['average_slots'] for x in q),
                         **{k:sum(x.get(k,0) for x in q) for k in
                            ('tasks','split','merge','calls','checked','wrong','new','replay_checks')})
    return dict(summary=stats,states=len(BANK),updates_per_event=[len(v) for v in INDEX.values()],
                max_ticket=max(x['narrow']['peak_ticket'] for x in rows),
                by_seed=[{k:v['acc'] for k,v in a.items()} for a in rows],
                first_seed=rows[0]['narrow']['transitions'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(run(),indent=2))
