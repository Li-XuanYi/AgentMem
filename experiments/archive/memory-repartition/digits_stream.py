"""Public Digits transfer pilot. No language model or user data.
Roles are feature clusters. Validation predictions precede the live update stream.
"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from collections import Counter
from random import Random
from itertools import product
import numpy as np
import json
from routing import partitions, Memory, Planner, initial, bits

D=4
PLANS=tuple(partitions(15,3))
EMPTY=(0,)*10
ROUTES=[tuple(next(g for g in p if g>>i&1) for i in range(D)) for p in PLANS]
NAMES=('hold','myopic','plan','oracle','reset','copy','replay2','singletons','prior')


def add(state,v):
    # Finite recency-sensitive counts. All fields use integer codes.
    return tuple(min(255,(3*a)//4+8*int(label==v)) for label,a in enumerate(state))


def answer(state):
    return max(range(10),key=lambda j:state[j]) if any(state) else -1


def replay(group,updates):
    s=EMPTY
    for h,label in updates:
        if group>>h&1:
            s=add(s,label)
    return s


def scenarios(support,targets):
    # Earlier task. The same compact source records are shared across all plans.
    # Store only predictions before any new writes. All tasks use the same four keys.
    outs=[]
    for route in ROUTES:
        out=[]
        for i,g in enumerate(route):
            counts=Counter(v for j in bits(g) for v in support[j])
            out.append(min(counts,key=lambda x:(-counts[x],x)))
        outs.append(out)
    # Two labels are known at issue. The two late label coordinates have an
    # exact finite outcome alphabet, including every unmatched class.
    known=targets[:2]
    possible=[]
    for i in (2,3):
        seen=sorted({out[i] for out in outs})
        possible.append(seen+([-1] if len(seen)<10 else []))
    rows=[]
    for a,b in product(*possible):
        y=known+[a,b]
        rows.append(tuple(10*sum(int(u==v) for u,v in zip(out,y))-(len(p)-1)
                          for out,p in zip(outs,PLANS)))
    observed=tuple(10*sum(int(u==v) for u,v in zip(out,targets))-(len(p)-1)
                   for out,p in zip(outs,PLANS))
    credit0=tuple(10*sum(int(u==v) for u,v in zip(out,known))-(len(p)-1)
                  for out,p in zip(outs,PLANS))
    return tuple(rows),rows.index(observed),credit0


def single(support,targets,updates,test,capacity):
    rows,y,prior=scenarios(support,targets)
    actual=rows[y]
    optimum=max(actual)
    plan0=PLANS[0]
    assert plan0==(15,)
    best=actual.index(optimum)
    records={}
    picks={'hold':plan0,'oracle':PLANS[best],
           'prior':PLANS[prior.index(max(prior))],'singletons':(1,2,4,8)}
    details={}
    for mode in ('myopic','plan'):
        p=Planner(4,capacity,PLANS,plan0,rows,mode=='plan')
        m=Memory(p,initial(4,EMPTY),3)
        worst=p.worst(m.classes(),15,3)
        for h,v in updates:
            m.write(h,lambda s:add(s,v))
        i,states=m.deploy(y)
        picks[mode]=PLANS[i]
        assert all(s==replay(g,updates) for g,s in states.items())
        records[mode]=states
        details[mode]={'regret':(optimum-actual[i])/40,'guarantee':worst/40,
                       'groups':len(PLANS[i]),'evals':m.calls,'states':len(m.bank),
                       'peak':m.peak,'plan':list(PLANS[i])}
        assert details[mode]['regret']<=details[mode]['guarantee']+1.e-9
        p.select.cache_clear()
        p.worst.cache_clear()
        p.loss.cache_clear()
    same=picks['plan']
    for mode in ('reset','copy','replay2'):
        picks[mode]=same
    out={}
    for name in NAMES:
        plans=picks[name]
        def materialize(g):
            if g==15:
                return replay(15,updates)
            if name=='reset':
                return EMPTY
            if name=='copy':
                return replay(15,updates)
            if name=='replay2':
                return replay(g,updates[-2:])
            return replay(g,updates)
        states=records.get(name) or {g:materialize(g) for g in plans}
        hits=0
        for h,v in test:
            key=next(g for g in plans if g>>h&1)
            hits+=answer(states[key])==v
            states[key]=add(states[key],v)
        out[name]=hits/len(test)
    return dict(test=out,**details)


def run(budget=4):
    X,y=load_digits(return_X_y=True)
    rows=[]
    for seed in range(20):
        train,test=train_test_split(np.arange(len(X)),train_size=.4,random_state=seed,stratify=y)
        scaler=StandardScaler().fit(X[train])
        cells=KMeans(n_clusters=16,n_init=4,random_state=seed).fit(scaler.transform(X[train]))
        atoms=cells.predict(scaler.transform(X[test]))
        rng=Random(seed+1927)
        groups=[[int(y[a]) for a,h in zip(test,atoms) if h==i] for i in range(16)]
        eligible=[a for a in groups if len(a)>=9]
        rng.shuffle(eligible)
        for offset in range(0,len(eligible)-3,4):
            keys=eligible[offset:offset+4]
            for r in range(4):
                for key in keys:
                    rng.shuffle(key)
                support=[key[:2] for key in keys]
                target=[key[2] for key in keys]
                # Exactly three distinct sources write while labels are pending.
                hset=rng.sample(range(4),3)
                updates=[(h,keys[h][j]) for j in (3,4) for h in hset]
                rng.shuffle(updates)
                future=[(h,keys[h][j]) for j in range(5,9) for h in range(4)]
                rng.shuffle(future)
                row=single(support,target,updates,future,budget)
                rows.append(dict(seed=seed,**row))
    summary={'trials':len(rows),'budget':budget}
    for mode in ('myopic','plan'):
        summary[mode]={k:float(np.mean([r[mode][k] for r in rows])) for k in
                       ('regret','guarantee','groups','evals','states','peak')}
    summary['accuracy']={k:float(np.mean([r['test'][k] for r in rows])) for k in NAMES}
    summary['changed_vs_myopic']=sum(r['myopic']['plan']!=r['plan']['plan'] for r in rows)
    summary['slot_histogram']=dict(Counter(r['plan']['groups'] for r in rows))
    summary['joint_cases']=sum(r['plan']['groups']>1 for r in rows)
    summary['seed_accuracy']={k:[float(np.mean([r['test'][k] for r in rows if r['seed']==s]))
                                  for s in range(20)] for k in NAMES}
    print(json.dumps(dict(summary=summary),indent=2))


if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
