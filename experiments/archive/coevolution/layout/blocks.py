"""An exact slot-barrier check and a one-outcome-per-episode bandit pilot.
Slot semantics are strict: a controller may UNION stored extents only.
"""
from itertools import combinations
from pathlib import Path
from collections import Counter
import json
import numpy as np

def edges(n):
    return tuple(frozenset((i,(i+1)%n,(i+3)%n)) for i in range(1,n))

def transmit(records, requested):
    # Maximal admissible union: an item outside requested cannot be erased.
    return frozenset().union(*(a for a in records if a<=requested))

def rewrite(n,s):
    return [frozenset([i]) for i in s]+[e for e in edges(n) if not e<=s]

def exact(n):
    old=edges(n)
    assert all(len(a&b)<=1 for a,b in combinations(old,2))
    mins=[n+1]*(n+1)
    for mask in range(1<<n):
        s={i for i in range(n) if (mask>>i)&1}
        r=rewrite(n,s)
        extra=len(r)-len(old)
        assert extra==len(s)-sum(e<=s for e in old)
        mins[len(s)]=min(mins[len(s)],extra)
        assert all(transmit(r,e)==e for e in old)
        assert all(bool(transmit(r,frozenset([i])))==(i in s) for i in range(n))
    assert mins[0]==0 and mins[1]==mins[n]==1 and min(mins[2:n])>=2
    return dict(n=n,examined=1<<n,minimum_extra_by_singleton_count=mins)

def delay_reduce(rng,idx,v,dim):
    # A fresh trajectory is sampled for each contrast; no counterfactual replay.
    order=np.argsort(np.arange(len(idx))+rng.integers(1,257,size=len(idx)))
    w=np.bincount(idx[order],weights=v[order],minlength=dim)
    counts=np.bincount(idx[order],minlength=dim)
    return w/np.maximum(counts,1)

def generic_frontier(n,slots_per_group):
    # Independently enumerate the best cardinality obtainable for each
    # additional slot price in a linear hypergraph, then solve a knapsack.
    rows=[sum(1<<i for i in e) for e in edges(n)]
    best={}
    for s in range(1<<n):
        price=s.bit_count()-sum((s&e)==e for e in rows)
        if 0 <= price <= slots_per_group and (price not in best or s.bit_count()>best[price].bit_count()):
            best[price]=s
    return best

def optimize(score,best):
    frontier={0:(0.,())}
    for v in abs(score):
        new={}
        for paid,(value,plan) in frontier.items():
            for extra,mask in best.items():
                c=paid+extra
                if c>1:continue
                candidate=(value+v*mask.bit_count(),plan+(mask,))
                if c not in new or candidate>new[c]:
                    new[c]=candidate
        frontier=new
    _,plan=max(frontier.values())
    idx=next(i for i,m in enumerate(plan) if m)
    return idx,[k for k in range(plan[idx].bit_length()) if plan[idx]>>k&1]

def pilot(seed=916,worlds=600,n=11,q=5,warm=400,probe=880,shift=False):
    # Hidden hot component, activation orientation, and iid fine effects.
    # All layouts train on the SAME coarse stream; singleton outcomes remain hidden.
    best=generic_frontier(n,1)
    data=Counter()
    paired=[]
    for t in range(worlds):
        rng=np.random.default_rng([seed,t])
        hot=int(rng.integers(q))
        orientation=rng.choice([-1,1])
        fine=rng.choice([-1,1],size=(q,n))
        g=rng.integers(q,size=warm)
        # All legacy triple requests have the same law within one component.
        c=rng.choice([-1,1],size=warm)
        arm=rng.choice([-1,1],size=warm)
        y=(rng.random(warm)<(.5+.15*orientation*(g==hot)*c*arm)).astype(float)
        score=delay_reduce(rng,g,2*(y-.5)*c*arm,q)
        pick=int(np.argmax(np.abs(score)))
        # The fine probe is a late choice between a singleton and the empty read.
        # Its sign is independent of ALL legacy data. Other reads reveal no sign.
        active=(hot+1)%q if shift else hot
        data['address_hit']+=pick==active
        j=rng.integers(n,size=probe)
        z=rng.choice([-1,1],size=probe)
        u=rng.random(probe)
        def play(region,support):
            # When the requested witness is unavailable, issue the empty read.
            # Outcomes on unsupported reads are independent of all hidden signs.
            can=np.isin(j,list(support))
            prob=.5+.30*(region==active)*fine[region,j]*can*(z>0)
            val=(u<prob).astype(float)
            fit=delay_reduce(np.random.default_rng([seed,t,23]),j,
                             2*z*(val-.5)*can,n)
            pred=(fit>0).astype(int)
            # Exact deployment expectation over uniform held-out (group,atom).
            return .30*float(region==active)*float(np.dot(pred,fine[region]))/(n*q)
        # freeze-then-query. One strong comparison can adapt online across episodes
        # if rewrites are free, but cannot change a sealed snapshot mid-batch.
        r=play(pick,range(n)); f=play(0,range(n)); a=play(pick,[0])
        data['adaptive']+=r
        data['fixed_global']+=f
        data['one_local']+=a
        g_opt,s_opt=optimize(score,best)
        ref=play(g_opt,s_opt)
        assert g_opt==pick and ref==r
        data['matched_optimizer']+=ref
        data['oracle_region']+=play(active,range(n))
        data['oracle_all_signs']+=.30*(fine[active]>0).sum()/(n*q)
        paired.append((r-f,r-a))
    e=np.array(paired)
    return dict(n=n,q=q,slots=q*(n-1)+1,worlds=worlds,warm=warm,probe=probe,
                shift=shift,mean={k:v/worlds for k,v in data.items()},
                delta_vs_fixed_and_local=e.mean(0).tolist(),
                paired_sem=(e.std(0,ddof=1)/np.sqrt(worlds)).tolist())

if __name__=='__main__':
    out={'seed':916,'barriers':[exact(n) for n in (7,8,9,11,13)],
         'aligned':pilot(),'shifted':pilot(shift=True)}
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(json.dumps(out,indent=2))