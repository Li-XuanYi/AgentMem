"""Synthesize nonlinear ternary actions whose branch credits cannot be evaluated.
Exact integer constraints are generated from the nullspace of the old experiment.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from itertools import product
import json, runpy
P=runpy.run_path(str(Path(__file__).with_name('pool-policy.py')))
X,Z,F=P['X'],P['Z'],P['freq']
rng=np.random.default_rng
W=np.array(list(product(range(3),repeat=3))[1:],dtype=int)
V=X[::81,:2]; R=X[:81,2:5]
idx=lambda a,w,t:(a*26+w)*3+t
B=[];forbidden=[];local=[]
for w,v in enumerate(W):
    D=[c for c in X[F==0] if c[5]==0 and (c[2:5]==v).all()]
    if not D:local.append(w)
    for c in D:
        forbidden.append(c)
        # Fix c6=0. Compare the three phase multiplicities.
        phase=(np.arange(3)[None,:]-V@c[:2,None])%3
        for k in (1,2):
            row=np.zeros((9,26,3))
            row[:,w]=(phase==0).astype(int)-(phase==k).astype(int)
            B.append(row.ravel())
C=np.stack(B)
assert C.shape==(60,702) and len(local)==8
E=np.repeat(np.eye(9),78,axis=1)
group=LinearConstraint(E,1,1);safe=LinearConstraint(C,0,0)
all_ids=np.arange(9)
def solve(g,mode='joint'):
    a=g.copy()
    if mode in ('alone','pure'):
        prior=np.isin(np.arange(26),local)
        allowed=np.where(prior if mode=='alone' else ~prior,1.,0.)
        a=np.where(allowed[None,:,None]==1,a,-np.inf)
    if mode in ('alone','unrestricted'):
        return a.reshape(9,-1).argmax(1)
    f=a.ravel()
    res=milp(-np.where(np.isfinite(f),f,0),integrality=np.ones(702),
        bounds=Bounds(0,np.isfinite(f).astype(float)),constraints=[group,safe],
        options=dict(mip_rel_gap=1e-10))
    assert res.success
    h=res.x.reshape(9,-1).argmax(1)
    assert not violation(h)
    return h
def violation(h):
    return int(np.max(np.abs(C[:,78*all_ids+h].sum(1))))
def target(h):
    t=h%3
    return (R@W[h//3].T+t[None,:]).T.reshape(-1)%3
def scores(table):
    return np.stack([table.reshape(9,81,3)[:,np.arange(81)[:,None],(R@W.T+t)%3].mean(1)
        for t in range(3)],axis=-1)
def evaluate(g,h):
    return float(g.reshape(9,-1)[all_ids,h].mean())
def compact(g,h):
    return dict(rate=evaluate(g,h),violation=violation(h),different=len(set(h//3)),
        unidentifiable_branches=int((~np.isin(h//3,local)).sum()),policy=h.tolist())
def restricted(g):
    # Extra comparator with the sum selector already supplied by the designer.
    s=V.sum(1)%3
    return np.stack([g[s==j].sum(0).argmax() for j in range(3)])[s]
def deploy(seed,h,table,n=4096):
    random=rng(seed);a,v,d,z=random.integers(3,size=(4,n))
    i=3*a+v
    w=np.zeros((n,6),dtype=np.int16);w[:,2:5]=W[h[i]//3]
    t=np.zeros_like(w);t[:,2:]=1
    u=(d-h[i]%3)%3
    x=P['execute'](random,0,a,w,t,u,z,False,(np.ones(n,int),v))
    ii=x@3**np.arange(5,-1,-1)
    assert (target(h)[ii]==d).all()
    return int((random.random(n)<table[ii,d]).sum())
def run(seed,kind,n):
    random=rng(seed)
    if kind=='sum':
        lines=np.array([i for i,w in enumerate(W) if sorted(w)==[0,1,2]])
        ids=random.choice(lines,3,replace=False)*3+random.integers(3,size=3)
        hidden=ids[V.sum(1)%3]
    else:
        hidden=solve(random.normal(size=(9,26,3)),'pure')
    assert violation(hidden)==0
    active=target(hidden)[:,None]==np.arange(3)
    blind=((X@random.permutation([0,0,1,1,2,2]))%3-1)[:,None]
    table=.12+.76*active+.09*blind
    gt=scores(table)
    # No observed sum can tell table and flipped apart.
    flipped=table-.18*blind
    assert np.max(np.abs(P['project'](table)-P['project'](flipped)))<1e-10
    counts=P['logging'](seed+8300,table,n)
    g=scores(P['read'](counts,n))
    h=solve(g)
    controls={k:compact(gt,solve(g,k)) for k in ('alone','unrestricted')}
    controls.update(joint=compact(gt,h),known_sum=compact(gt,restricted(g)),best_sum=compact(gt,restricted(gt)),
        ideal=compact(gt,hidden),best_alone=compact(gt,solve(gt,'alone')))
    assert abs(evaluate(gt,h)-evaluate(scores(flipped),h))<1e-8
    return dict(kind=kind,seed=seed,n=n,old=float(table.mean()),controls=controls,
                observed=deploy(seed+9800,h,table),trials=4096)
if __name__=='__main__':
    records=[];summary=[]
    for kind in ['sum','integer']:
        for n in [24300,97200]:
            jobs=[run(j,kind,n) for j in range(1703,1711)]
            records+=jobs
            out={k:float(np.mean([j['controls'][k]['rate'] for j in jobs])) for k in jobs[0]['controls']}
            out.update(kind=kind,n=n,old=float(np.mean([j['old'] for j in jobs])),
                unsafe_unrestricted=sum(j['controls']['unrestricted']['violation']>0 for j in jobs),
                invisible=sum(j['controls']['joint']['unidentifiable_branches'] for j in jobs),
                observed=sum(j['observed'] for j in jobs),trials=sum(j['trials'] for j in jobs))
            summary.append(out);print(out,flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=summary,runs=records),indent=2),
        encoding='utf-8')
