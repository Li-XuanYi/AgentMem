"""Choose a behavior-preserving representation and derive delayed weights.
The reader receives version, state, signed audit, never x or the protected query.
"""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from scipy.linalg import hadamard
from carrier import S
N=16
Q=np.repeat([.175,.175,.65],2)
D=np.stack([S[:,i]==a for i in range(3) for a in (-1,1)],axis=1)*Q
H=hadamard(N)[1:]
WORLDS=160

def enumerate_fiber(ids,K):
    M=D[ids].T
    solutions=[]
    for k in range(1,np.linalg.matrix_rank(M)+1):
        for I in combinations(range(len(ids)),k):
            a=M[:,I]
            if np.linalg.matrix_rank(a)!=k:continue
            z=np.linalg.lstsq(a,K,rcond=None)[0]
            if min(z)<1e-9 or np.max(abs(a@z-K))>1e-9:continue
            p=np.zeros(len(ids));p[list(I)]=z
            solutions.append(p)
    if not solutions:return None
    if len(solutions)==1:return {'cost':None,'law':solutions[0]}
    assert len(solutions)==2
    q=np.mean(solutions,axis=0)
    d=(solutions[0]-solutions[1])/2
    # Least-second-moment inverse for the balanced public table, hidden protected action.
    # If the constrained query has no solution the proposed channel fails certification.
    A=M*d
    if np.any(q<1e-10):return {'cost':None}
    r=np.linalg.lstsq(A/np.sqrt(q),K,rcond=None)[0]/np.sqrt(q)
    if not np.allclose(A@r,K):return {'cost':None}
    return dict(cost=float(q@r**2),q=q,d=d,r=r,overlap=float(np.minimum(*solutions).sum()))

def optimize(nu):
    K=Q*(.5+.5*np.array([0,0,0,0,-nu,nu]))
    allc=[]
    for choice in combinations(range(1,8),3):
        a=np.array([0,*choice]);b=np.setdiff1d(np.arange(8),a)
        g=[enumerate_fiber(ids,K) for ids in [a,b]]
        if None in g:continue
        cost=max(float('inf') if u['cost'] is None else u['cost'] for u in g)
        allc.append((cost,a,b,g))
    best=min(allc,key=lambda z:z[0])
    return best, len(allc),sum(np.isfinite(z[0]) for z in allc),K

def archive(rng,f,I,U,rep,mode='full'):
    # Random sign and row are exactly stratified, independent of case identities.
    k=np.repeat(np.arange(N-1),rep)
    sign=1-2*(np.arange(len(k))%2)
    x=rng.integers(N,size=len(k))
    e=H[k,x]*sign
    laws=U['q']+e[:,None]*U['d']
    s=(rng.random(len(k))[:,None]>laws.cumsum(axis=1)).sum(axis=1)
    j=rng.choice(3,size=len(x),p=Q[::2])
    # The protected action controls the outcome. A separate randomized audit
    # action has been integrated into the signed residual, always in {-1,1}.
    margin=np.where(j==2,S[I[s],2],-.4)
    y=np.where(2*rng.random(len(x))<1+f[x]*margin,1,-1)
    raw=np.bincount(x,weights=y,minlength=N)/np.maximum(1,np.bincount(x,minlength=N))
    return (k,sign,s,y),raw

def scores(data,r):
    k,sign,s,y=data
    return H.T@np.bincount(k,weights=r[s]*sign*y,minlength=N-1)*(N-1)/len(k)

def run():
    sweeps=[]
    for nu in [0,.125,.25,.50,.75,.875,.9375]:
        (cost,a,b,g),feasible,live,K=optimize(nu)
        assert abs(cost-(1+3*nu**2)/(1-nu)**2)<1e-7
        sweeps.append(dict(nu=nu,cost=cost,per_query=(N-1)*cost,feasible=feasible,live=int(live),first=a.tolist(),second=b.tolist(),overlap=g[0]['overlap']))
    (cost,a,b,g),_,_,K=optimize(.5)
    U=g[0]
    # The equal-magnitude gain is calibrated on action-independent outcomes.
    u=np.sign(U['r']);u/=U['d']@u
    raw_effect=np.array([-.4,-.4,-.4,-.4,-1,1])
    assert np.isclose(K@raw_effect,.185)
    assert np.isclose((U['d']*u)@D[a]@raw_effect,-.14)
    assert np.isclose((U['d']*U['r'])@D[a]@raw_effect,.185)
    tables={}
    for rep in [128,512,2048,8192]:
        res={}
        for w in range(WORLDS):
            rng=np.random.default_rng([732,w,rep])
            f=rng.permutation(np.tile([-1,1],N//2))
            data,raw=archive(rng,f,a,U,rep)
            other,vraw=archive(rng,f,a,U,rep)
            idx=rng.integers(N,size=4096)
            test=rng.random(4096)*2
            coin=rng.choice([-1,1],size=4096)
            for name,r in [('compiled',U['r']),('scalar',u),('raw',None),('no_label',np.zeros(4))]:
                est=raw if r is None else scores(data,r)
                val=vraw if r is None else scores(other,r)
                p=np.ones(N,int);p[np.argsort(est)[:N//2]]=-1
                decided=p@val/N>.055
                act=p[idx] if decided else coin
                z=float(np.mean(test<1+.185*f[idx]*act))
                res.setdefault(name,[]).append([f@est/N,np.mean(p==f),decided,z])
        def stats(x):
            x=np.array(x)
            return {'contrast':x[:,0].mean(),'agreement':x[:,1].mean(),'admit':x[:,2].mean(),
               'test':x[:,3].mean(),'se':x[:,3].std(ddof=1)/np.sqrt(len(x))}
        tab={k:stats(v) for k,v in res.items()}
        diff=np.array(res['compiled'])[:,3]-np.array(res['scalar'])[:,3]
        tables[rep]={'samples_per_split':rep*(N-1),'methods':tab,'paired_diff':diff.mean(),'paired_se':diff.std(ddof=1)/np.sqrt(WORLDS)}
        print(rep,{k:[round(d['contrast'],3),round(d['test'],4)] for k,d in tab.items()})
    return dict(worlds=WORLDS,n=N,design=sweeps,first_codes=a.tolist(),weights=U['r'].tolist(),scalar=u.tolist(),table=tables)
if __name__=='__main__':
    out=run();print(out['design'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
