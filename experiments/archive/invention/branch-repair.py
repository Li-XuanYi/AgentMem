"""Turn old signed credit into a new class, without a second pass over any root.
Training consumes ONE response bit per scheduled group, plus late signed reward.
Exact enumerations and population counts are separated from finite-sample trials.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from branch import Compiler,Machine,holds,width,population,separate,bits,odd_even
import numpy as np
from pathlib import Path
import json
from itertools import product,combinations
from functools import lru_cache

def prepare(c):
    # Entire schedule is frozen BEFORE any new type touches the system.
    probes=dict.fromkeys(c.questions)
    rows=[]
    for i,proof in enumerate(c.cert):
        candidates=[]
        for u,v,val in proof:
            bad=(u,v,not val)
            expr={q+(bad,):int(w) for w,q in zip(c.U[i],c.questions) if w}
            candidates.append(expr);probes.update(expr)
        rows.append(candidates)
    return tuple(probes),rows

def revise(c,archive,tests):
    # archive maps scheduled test to an aggregate (count, signed sum).
    # This fast decoder assumes at most one new type.
    def read(expr):
        return sum(v*archive[q] for q,v in expr.items())
    W=np.asarray(c.U,dtype=float)@np.array([archive[q] for q in c.questions])
    patch=np.zeros_like(W);selected=[]
    for i,row in enumerate(tests):
        terms=np.array([read(eq) for eq in row])
        active=np.flatnonzero(abs(terms[:,0])>1e-8)
        if len(active):
            patch[i]=terms[active[0]]
            if not np.allclose(terms[active],patch[i]):
                return W,None,None
            selected.append((i,int(active[0])))
    if not selected:return W,W,[]
    result=np.vstack([W-patch,patch.sum(0)])
    if np.any(result[:,0]<-1e-8) or np.any(abs(result[:,1])-result[:,0]>1e-8) or result[-1,0]<1e-8:
        return W,None,None
    return W,result,selected

def summarize(probes,machines,mass,y):
    # Simulator only. Each bit is aggregated on its own matched population.
    records=np.array([mass,np.array(mass)*y]).T
    return {q:np.array([holds(m,q) for m in machines])@records for q in probes}

def check():
    out=[]
    for k in (1,2,3,4,6,8,12,16):
        for seed in range(8):
            rng=np.random.default_rng([17,seed,k])
            m=separate(k+2,2,seed+53*k,7)
            c=Compiler(2,population(m[:k]))
            probes,rows=prepare(c)
            # Arbitrary prevalence shifts; credit may have either sign.
            n=rng.integers(1,20,k+1)
            y=rng.choice([-1,1],size=k+1)
            source=c.types+[m[k]]
            v=summarize(probes,source,n,y)
            old,new,chosen=revise(c,v,rows)
            assert np.allclose(new[:,0],n) and np.allclose(new[:,1],n*y)
            assert np.allclose(old.sum(0),new.sum(0))
            _,stable,change=revise(c,summarize(probes,c.types,n[:-1],y[:-1]),rows)
            assert not change and len(stable)==k
            # Recover the extended finite graph using NEW matched traffic.
            c2=Compiler(2,population(source))
            assert c2.n==k+1 and not any(d[0] for d in c2.residuals(population(source))[0])
            assert set(c.types)<=set(c2.types)
            # Long continuations are generated only after learning.
            # There was no held-out graph name in the logs. Check novel graph
            # by matching it against the unique added learned type.
            a=next(iter(set(c2.types)-set(c.types)))
            words=[tuple(rng.integers(2,size=257)) for _ in range(10)]+[()]
            assert all((a(u)==a(vv))==(m[k](u)==m[k](vv)) for u,vv in combinations(words,2))
            multi=source+[m[k+1]]
            mass=np.append(n,6)
            _,two,_=revise(c,summarize(probes,multi,mass,np.append(y,-1)),rows)
            good=two is not None and np.allclose(two[:-1],new[:-1])
            out.append(dict(k=k,seed=seed,probes=len(probes),width=max(map(width,probes)),
                transitions=max(len(m.trans) for m in c.types),
                changed_rows=len(chosen),old_l1=int(np.abs(old[:,1]-new[:-1,1]).sum()),
                raw_credit_error=int(np.abs(new[:,1]-n*y).sum()),
                two_types='reject' if two is None else ('old_repaired' if good else 'silent_error')))
    return out

def single(a,ni,seed):
    # A protocol requiring three pair tests for the structural alarm (K=4).
    # Branch order is anonymous and the final signed feedback is noisy.
    old,_=odd_even(3)
    c=Compiler(6,population(old))
    probes,rows=prepare(c)
    new=bits((0,1,0))
    src=c.types+[new]
    alias=np.array([holds(new,q) for q in c.questions])
    coeff=np.array(c.U,float)@alias
    assert list(sorted(coeff))==[0,0,0,1]
    affected=int(np.argmax(coeff))
    # Counts and delayed signs come from independent population draws.
    p=np.full(5,(1-a)/4);p[-1]=a
    y=np.full(5,.75);y[-1]=-.75
    Q=np.array([[holds(m,q) for m in src] for q in c.questions])
    # Deterministic inputs to the simulator only, never sent to the learner.
    # Assign an independent Bernoulli estimate to every scheduled residual.
    mapping={q:i for i,q in enumerate(probes)}
    V=np.array([[holds(m,q) for m in src] for q in probes])
    U=np.array(c.U,float)
    programs=[]
    for i,row in enumerate(rows):
        for expr in row:
            programs.append((i,np.array([mapping[q] for q in expr]),np.array(list(expr.values()))))
    rng=np.random.default_rng([seed,ni,int(a*100)])
    trials=200
    cnt=rng.binomial(ni,V@p,size=(trials,len(probes)))/ni
    which=np.zeros((trials,c.n),dtype=int)-1
    for z,(i,ids,v) in enumerate(programs):
        cutoff=np.linalg.norm(v)*np.sqrt(np.log(2*len(programs)/.05)/(2*ni))
        active=(np.abs(cnt[:,ids]@v)>cutoff)&(which[:,i]==-1)
        which[active,i]=z
    # Independent held-out split under the SAME precommitted schedule.
    # Three-way draw: Q=1,Y=1 / Q=1,Y=-1 / Q=0. No root IDs reach the decoder.
    def signed(choices):
        n1=rng.binomial(ni,choices@(p*(1+y)/2),size=(trials,len(choices)))
        minus=choices@(p*(1-y)/2)
        n2=rng.binomial(ni-n1,minus/(1-choices@(p*(1+y)/2)))
        return (n1-n2)/ni
    late=signed(V)
    stale=late[:,[mapping[q] for q in c.questions]]@U.T
    patch=np.zeros_like(stale)
    for i in range(c.n):
        for z in np.unique(which[:,i]):
            if z==-1:continue
            _,ids,v=programs[z];mask=which[:,i]==z
            patch[mask,i]=late[mask][:,ids]@v
    updated=np.column_stack([stale-patch,patch.sum(1)])
    # Execution for evaluation assumes the learned old graph plus one "other"
    # on a FRESH root. Match its observed proof, not its hidden identity.
    predicted=np.where(updated>=0,1,-1)
    frozen=np.column_stack([np.where(stale>=0,1,-1),np.ones(trials)])
    reuse=np.column_stack([frozen[:,:-1],frozen[:,affected]])
    scores=.5+.5*(predicted@(p*y))
    ref=.5+.5*(reuse@(p*y))
    return dict(alpha=a,n_per_probe_per_split=ni,probes=len(V),trials=trials,
       scheduled=2*ni*len(V),alarm=float(np.mean(np.any(which>=0,axis=1))),
       success=float(scores.mean()),frozen=float(ref.mean()),
       diff_se=float(np.std(scores-ref,ddof=1)/np.sqrt(trials)),
       mass_error=float(np.mean(abs(updated[:,-1]-a*y[-1]))),
       truth=float(a*y[-1]),estimated=float(updated[:,-1].mean()),affected=affected)
if __name__=='__main__':
    z=check()
    print(len(z),{s:sum(row['two_types']==s for row in z) for s in ('reject','silent_error','old_repaired')})
    tables=[single(a,n,561) for a in (0,.1,.25) for n in (256,1024,4096)]
    for r in tables:print(r['alpha'],r['n_per_probe_per_split'],r['probes'],r['alarm'],r['success'],r['frozen'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(exact=z,noisy=tables),indent=2)+'\n',encoding='utf8')
