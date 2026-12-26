"""Synthesize a new executable binary reading and its local credit experiments.
Rows enumerate lexicographic histories of fair binary choices, -1 before +1.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np

def increments(f):
    f=np.asarray(f,dtype=float)
    n=f.size
    assert n>=2 and n&(n-1)==0 and abs(f.mean())<1e-10
    prev=np.zeros(n); out=[]
    for j in range(1,n.bit_length()):
        b=n>>j
        now=f.reshape(-1,b).mean(axis=1).repeat(b)
        out.append(now-prev);prev=now
    return np.stack(out,axis=1)

def policies(f):
    """Joint experiment policies. Zero mass prefixes use a fair fallback."""
    a=increments(f)
    n,h=a.shape
    out=np.empty((2,n-1))
    for row,s in enumerate((-1,1)):
        for t in range(h):
            mass=(1+s*f).reshape(1<<t,2,-1).sum(axis=2)
            total=mass.sum(axis=1)
            out[row,2**t-1:2**(t+1)-1]=np.divide(mass[:,1],total,
                out=np.full(len(total),.5),where=total>0)
    return out

def affine(z):
    return 0 if len(z)==1 else int(np.linalg.matrix_rank(z[1:]-z[:1],tol=1e-9))

def compile_codes(f,mode='small'):
    """p(x,code), decoder(code,step), emitted bit(code).
    'small' uses exactly affine dimension + 1 codes within each sign.
    'exact' means deterministic; 'base' is the general 2H construction.
    """
    d=increments(f);n,h=d.shape;probs=[];points=[];labels=[]
    for c in (-1,1):
        mask=(f==c)
        z=c*d[mask]
        r=affine(z)
        if mode=='exact':
            v,idx=np.unique(z,axis=0,return_inverse=True)
            p=np.eye(len(v))[idx.ravel()]
        elif mode=='bit':
            v=z.mean(axis=0,keepdims=True);p=np.ones((len(z),1))
        elif mode=='base':
            p=(1+z)/(h+1)
            v=(h+1)*np.eye(h)-1
        elif r==0:
            v=z[:1];p=np.ones((len(z),1))
        elif r==h-1:
            low=z.min(axis=0)
            v=low+(1-low.sum())*np.eye(h)
            p=(z-low)/(1-low.sum())
        else:
            # A simplex in the affine span, not an axis-aligned box in R^H.
            ref=z.mean(axis=0)
            B=np.linalg.svd(z-ref,full_matrices=False)[2][:r]
            coords=(z-ref)@B.T; lo=coords.min(axis=0)
            size=(coords-lo).sum(axis=1).max()
            q=(coords-lo)/size
            p=np.c_[1-q.sum(axis=1),q]
            v=ref+(lo+size*np.vstack([np.zeros((1,r)),np.eye(r)]))@B
        block=np.zeros((n,len(v)));block[mask]=p
        probs.append(block);points.append(c*v);labels.extend([c]*len(v))
    E=np.column_stack(probs);V=np.vstack(points);G=np.array(labels)
    assert E.min()>-1e-8 and np.allclose(E.sum(axis=1),1)
    E=np.maximum(E,0);E/=E.sum(axis=1,keepdims=True)
    assert np.allclose(E@G,f)
    if mode!='bit':assert np.allclose(E@V,d)
    return E,V,G

def verify(f):
    d=increments(f);n,h=d.shape
    for j in range(h):
        r=d[:,j].reshape(2**j,2,-1)
        assert np.allclose(r.sum(axis=1),0) and np.allclose(r,r[:,:,:1])
    assert np.allclose(d.sum(axis=1),f)
    assert np.allclose(d.T@d,np.diag((d*d).sum(axis=0)))
    for row,s in zip(policies(f),(-1,1)):
        mass=np.ones(1)
        for j in range(h):
            p=row[2**j-1:2**(j+1)-1]
            mass=np.stack([mass*(1-p),mass*p],axis=1).ravel()
        assert np.allclose(mass,(1+s*f)/n)

@lru_cache(None)
def pool(h=4):
    # Canonical orientation. Between f and -f the training signal selects.
    n=1<<h
    assert h<=4
    candidates=[]
    for plus in combinations(range(1,n),n//2-1):
        f=-np.ones(n,dtype=np.int8);f[0]=1;f[list(plus)]=1
        candidates.append(f)
    a=np.stack(candidates)
    cost=[];det=[];energy=[];peak=[];basis=[]
    for f in a:
        verify(f)
        d=increments(f)
        E,V,G=compile_codes(f)
        assert len(V)==sum(1+affine(d[f==c]) for c in (-1,1))
        cost.append(len(V))
        det.append(len(np.unique(d,axis=0)))
        energy.append(float(E.mean(axis=0)@(V**2).sum(axis=1)))
        peak.append(float(np.abs(V).max()))
        basis.append(d)
    return a,np.array(cost),np.array(det),np.array(energy),np.array(peak),np.array(basis)

def synthesize(observed,old=None,budget=8,deterministic=False,penalty=0.):
    h=len(observed).bit_length()-1
    F,cost,det,energy,peak,d=pool(h)
    good=(det if deterministic else cost)<=budget
    if old is not None:
        for cell in np.unique(old):
            good&=(F[:,old==cell].sum(axis=1)==0)
    if not np.any(good):return None
    values=np.einsum('ij,j->i',F,observed)/len(observed)
    i=int(np.argmax(np.where(good,np.abs(values)-penalty*energy,-np.inf)))
    return (F[i] if values[i]>=0 else -F[i]).copy(),i

def settle(rng,codebook,paths,y):
    E,V,G=codebook
    # Only a code index remains at time of settlement. Repeated cdf values
    # can occur if an individual receipt has zero probability.
    c=np.minimum((rng.random(len(paths))[:,None]>=np.cumsum(E[paths],axis=1)).sum(axis=1),len(V)-1)
    return (V[c]*y[:,None]).mean(axis=0)
