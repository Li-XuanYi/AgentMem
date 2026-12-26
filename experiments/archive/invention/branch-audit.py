"""Audit the compiled signed certificates using independent anonymous one-bit samples."""
from pathlib import Path
import json
from itertools import product
from math import log
from branch import (Machine, Compiler, diagnose, population, holds, evalbit,
                    odd_even, width, np)

def all_types():
    known=set()
    count=0
    for n in range(1,4):
        for flat in product(range(n),repeat=2*n):
            raw=Machine(tuple(zip(flat[::2],flat[1::2])))
            if all(len({r[i] for r in raw.trans})==n for i in range(2)):
                continue
            t=diagnose(2,(),population([raw]))[0]
            if all(len({r[i] for r in t.trans})==len(t.trans) for i in range(2)):
                continue
            known.add(t)
            count+=1
    return sorted(known,key=lambda x:x.trans),count

def cached(c):
    pairs,logbook=c.residuals(lambda q:0)
    programs=list(logbook)
    index={q:i for i,q in enumerate(programs)}
    specs=[[(index[q+(mismatch,)],int(a)) for a,q in zip(c.U[i],c.questions) if a]
           for _,i,mismatch in pairs]
    assert max(map(len,programs))<=c.b+1
    assert max(map(width,programs))<=2*(c.b+1)
    return programs,specs

def verify(seed=384):
    rng=np.random.default_rng(seed)
    pool,nraw=all_types()
    records=[]
    for k in (2,4,8,16):
        for case in range(8):
            old=[pool[i] for i in rng.choice(len(pool),k,replace=False)]
            c=Compiler(2,population(old,rng.integers(1,9,k).tolist()))
            assert set(c.types)==set(old)
            new=[x for x in pool if x not in old]
            probes,specs=cached(c)
            # All possible singleton types in the small machine universe.
            signs=np.array([[holds(t,q) for t in pool] for q in c.questions],dtype=int)
            w=np.asarray(c.U,dtype=int)@signs
            assert np.all(w.sum(axis=0)==1)
            first=np.argmax(signs,axis=0)
            assert np.all(w[first,np.arange(len(pool))]==1)
            for j,t in enumerate(pool):
                i=first[j]
                compatible=all(evalbit(t,e) for e in c.cert[i])
                assert compatible==(t in old)
            # Independent check of every product query vs direct multiplication.
            ans=np.array([[holds(t,q) for t in pool] for q in probes],dtype=int)
            entries,_=c.residuals(lambda q:0)
            for spec,(_,i,e) in zip(specs,entries):
                target=w[i]*np.array([evalbit(t,e) for t in pool],dtype=int)
                assert np.array_equal(target,sum(a*ans[j] for j,a in spec))
            # Arbitrary frequency change vs a blind mixture over ALL new types.
            unchanged=rng.integers(0,2000,k).tolist()
            nulls,_=c.residuals(population(old,unchanged))
            assert all(v==0 for v,_,_ in nulls)
            shifted=rng.integers(1,20,len(pool)).tolist()
            alt,_=c.residuals(population(pool,shifted))
            earliest=min(first[j] for j,t in enumerate(pool) if t not in old)
            assert any(v>0 and i==earliest for v,i,e in alt)
            records.append(dict(k=k,case=case,tests=len(specs),queries=len(probes),
                  max_comparisons=max(map(len,probes)),max_paths=max(map(width,probes)),
                  first_new=int(earliest),negative_credits=int((w<0).sum()),
                  negative_residuals=sum(bool(v<0) for v,i,e in alt)))
    return dict(raw_irreversible=nraw,canonical_irreversible=len(pool),
                old_libraries=len(records),old_and_new_cases=len(records)*len(pool),
                rows=records)

def parity():
    rows=[]
    for d in range(2,5):
        old,new=odd_even(d)
        c=Compiler(2*d,population(old))
        p,specs=cached(c)
        null=population(old)
        alt=population(new)
        assert all(null(q)==alt(q) for q in p if len(q)<d or width(q)<2*d)
        z,_=c.residuals(alt)
        assert max(v for v,i,e in z)>0
        assert any(null(q)!=alt(q) for q in p)
        rows.append(dict(d=d,types=len(old),max_paths=max(map(width,p)),
          max_comparisons=max(map(len,p)),queries=len(p),scores=len(z),
          changed_scores=int(sum(v!=0 for v,i,e in z))))
    return rows

def contrast(c,probes,specs):
    # Merge duplicate columns before assigning variance bounds.
    codes=np.zeros((len(specs),len(probes)),dtype=int)
    for k,spec in enumerate(specs):
        for j,a in spec:codes[k,j]+=a
    return codes

def noisy(alpha=.05,worlds=400,seed=2119):
    rng=np.random.default_rng(seed)
    old,outsiders=odd_even(3)
    x=outsiders[1] # 010
    c=Compiler(6,population(old))
    probes,specs=cached(c)
    C=contrast(c,probes,specs)
    types=old+outsiders
    basis=np.array([[holds(t,q) for t in types] for q in c.questions])
    A=np.array([[holds(t,q) for t in types] for q in probes])
    # Pair comparisons reduce to the three designated bits or constants.
    decoded=np.array([[int(t((2*i,))==t((2*i+1,))) for i in range(3)] for t in types])
    assert decoded[5].tolist()==[0,1,0]
    anchor=(1+(2*decoded[:4]-1)@(2*decoded[5]-1))/4
    p_pair=.9/4+.1*anchor
    w=np.asarray(c.U,int)@basis
    v=w[:,5]
    p_credit=.9/4+.1*np.array([v[c.types.index(t)] for t in old])
    scenarios={
        'old_uniform':[.25]*4+[0]*4,
        'old_frequency':[.7,.1,.1,.1]+[0]*4,
        'old_pair_twin':p_pair.tolist()+[0]*4,
        'old_credit_twin':p_credit.tolist()+[0]*4,
        'new_010':[.225]*4+[0,.1,0,0],
        'new_uniform':[.225]*4+[.025]*4,
        'new_010_rare':[.2475]*4+[0,.01,0,0],
    }
    assert np.allclose(np.array(scenarios['old_pair_twin'])@decoded,
                       np.array(scenarios['new_010'])@decoded)
    assert np.allclose(basis@scenarios['old_credit_twin'],basis@scenarios['new_010'])
    p0=A@scenarios['old_uniform']
    assert not np.any(((p0==0)&(A[:,5]!=0))|((p0==1)&(A[:,5]!=1)))
    assert np.count_nonzero(C@A[:,5])==1
    assert np.all(C@A[:,:4]==0)
    # Sparse row products, independent Bernoulli batches per distinct query.
    from scipy.sparse import csr_matrix
    sparse=csr_matrix(C)
    def run(mass,n):
        p=A@mass
        drift=sparse@p
        threshold=np.sqrt((C*C).sum(1)*log(len(C)/alpha)/(2*n))
        ans=rng.binomial(n,p,size=(worlds,len(p)))
        z=sparse@ans.T/n
        coupled=np.any(z>threshold[:,None],axis=0)
        # Direct support guard. Two-sided on exact 0/1 legacy query probabilities.
        support=np.any((ans[:,p0==0]!=0),axis=1)|np.any((ans[:,p0==1]!=n),axis=1)
        # Separate baselines get at least as many samples, per distinct question.
        price=n*len(probes)
        mc=price//len(c.questions)
        est=np.asarray(c.U,int)@rng.binomial(mc,basis@mass,size=(worlds,len(c.questions))).T/mc
        bound=np.sqrt((np.asarray(c.U,int)**2).sum(1)*log(2*c.n/alpha)/(2*mc))
        mass_alarm=np.any(abs(est-.25)>bound[:,None],axis=0)
        npair=price//3
        pair=rng.binomial(npair,np.array(mass)@decoded,size=(worlds,3))/npair
        pair_bound=np.sqrt(log(6/alpha)/(2*npair))
        pair_alarm=np.any(abs(pair-.5)>pair_bound,axis=1)
        return dict(mass=mass,max_expected=float(drift.max()),
            positive_expected=int((drift>1e-9).sum()),audit=int(coupled.sum()),
            support=int(support.sum()),either=int((coupled|support).sum()),
            frequency=int(mass_alarm.sum()),pair_frequency=int(pair_alarm.sum()))
    results={}
    for n in [128,1024,4096,16384]:
        results[n]={name:run(p,n) for name,p in scenarios.items()}
    return dict(worlds=worlds,seed=seed,alpha=alpha,distinct_queries=len(probes),
          residuals=len(C),new_type_credit=v.tolist(),scenarios=results)

if __name__=='__main__':
    out=dict(parity=parity(),noisy=noisy(),exact=verify())
    print(out['parity'],out['exact']['old_and_new_cases'])
    for n,groups in out['noisy']['scenarios'].items():
        print(n,{k:[r['audit'],r['support'],r['frequency'],r['pair_frequency']] for k,r in groups.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
