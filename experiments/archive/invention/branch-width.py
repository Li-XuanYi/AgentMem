"""Synthesize a one-bit novelty experiment from old machines and a path budget.
No future point, label or frequency enters compilation. Costs are per independent root.
"""
from branch import *
from scipy.optimize import linprog
from scipy.stats import binom
from pathlib import Path
import json

def design(old,A,b):
    # Target: departures visible already in the joint one-step profile.
    # Exclude constant comparisons; deeper-word changes require additional menus.
    tools=[(i,) for i in range(A)]
    E=[(u,v,True) for u,v in combinations(tools,2)
        if len(set(evalbit(t,(u,v,True)) for t in old))>1]
    known={tuple(int(evalbit(t,e)) for e in E) for t in old}
    assert len(known)==len(old)
    allx=list(product([0,1],repeat=len(E)))
    ids=[idx for idx,x in enumerate(allx) if x in known]
    unseen=[idx for idx,x in enumerate(allx) if x not in known]
    # A panel runs all its words on the same snapshot.
    panels={tuple(j for j,(u,v,_) in enumerate(E) if u in chosen and v in chosen)
            for chosen in combinations(tools,b)}
    P=sorted(p for p in panels if not any(set(p)<set(q) for q in panels))
    X=np.array(allx)
    cut=[0]; cols=[]; rare=[]
    for p in P:
        a=X[:,list(p)]@(2**np.arange(len(p)))
        cols.append(np.eye(2**len(p))[a])
        cut.append(cut[-1]+2**len(p))
        rare.append((~np.isin(a,a[ids])).astype(float))
    # First ask if a one-sided experiment can cover every new profile.
    inc=np.stack(rare,axis=1)
    m=len(P)
    r=linprog(np.r_[np.zeros(m),-1.],
          A_ub=np.c_[-inc[unseen],np.ones(len(unseen))],b_ub=np.zeros(len(unseen)),
          A_eq=[np.r_[np.ones(m),0.]],b_eq=[1.],method='highs')
    assert r.success
    if -r.fun>1e-8:
        z=inc@r.x[:m]; mode='witness'
        scale=-r.fun; pi=r.x[:m]
    else:
        M=np.hstack(cols);l=M.shape[1]
        slices=np.zeros((l,m))
        for j in range(m):slices[cut[j]:cut[j+1],j]=1
        G=np.vstack([np.c_[-M[unseen],np.zeros((len(unseen),m)),np.ones(len(unseen))],
           np.c_[np.eye(l),-slices,np.zeros(l)],np.c_[-np.eye(l),-slices,np.zeros(l)]])
        H=np.vstack([np.c_[M[ids],np.zeros((len(ids),m+1))],np.r_[np.zeros(l),np.ones(m),0]])
        r=linprog(np.r_[np.zeros(l+m),-1.],A_ub=G,b_ub=np.zeros(len(G)),A_eq=H,b_eq=np.r_[np.zeros(len(ids)),1],
                  bounds=[(None,None)]*l+[(0,None)]*(m+1),method='highs')
        assert r.success
        z=M@r.x[:l]
        mode='signed' if -r.fun>1e-8 else 'ambiguous'
        scale=-r.fun;pi=r.x[l:l+m]
    assert np.allclose(z[ids],0) and np.min(z[unseen])>=scale-1e-8
    return dict(width=b,mode=mode,margin=round(float(scale),8),probes=len(P),
                nonzero=int(sum(pi>1e-7)),unknowns=len(unseen))

def power(policy,eps,n):
    if policy['mode']=='witness':
        return float(1-(1-eps*policy['margin'])**n)
    if policy['mode']=='ambiguous':return None
    # Randomize bounded readout into a sign bit. Under every old distribution,
    # it is exactly a fair coin. Use the upper 5% binomial tail.
    cutoff=binom.isf(.05,n,.5)
    return float(binom.sf(cutoff,n,(1+eps*policy['margin'])/2))

def run():
    result={}
    for d in (3,4,5,6):
        for kind in ['parity','star']:
            old=odd_even(d)[0] if kind=='parity' else [bits(tuple(int(i==j) for i in range(d))) for j in range(d)]
            c=Compiler(2*d,population(old))
            arr=[]
            for width in range(2,2*d+1,2):
                p=design(c.types,2*d,width)
                p['min_power_at_1pct']={n:power(p,.01,n) for n in [128,300,1024,4096,65536,1000000]}
                arr.append(p)
            assert arr[-1]['mode']=='witness' and all(row['mode']!='witness' for row in arr[:-1])
            if kind=='parity':assert all(row['mode']=='ambiguous' for row in arr[:-1])
            if kind=='star':assert all(row['mode']=='signed' for row in arr[1:-1])
            print(d,kind,[(x['mode'],x['margin']) for x in arr])
            result[kind+str(d)]=arr
    return result

if __name__=='__main__':
    data=run()
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
