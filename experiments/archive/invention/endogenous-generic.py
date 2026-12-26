"""Unstructured optimal design. Give a standard information-matrix optimizer
every nonempty binary predicate, with no preference for pure concepts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from itertools import product
import numpy as np
from pathlib import Path
import json

def solve(k,h,A,B):
    tests=np.array(list(product([0.,1.],repeat=k)))[1:]
    size=tests.sum(1)
    X=tests*np.sqrt(k/size)[:,None]
    label=np.repeat(np.arange(h),k//h)
    P=(label[:,None]==label[None,:])*float(h/k)
    # Simultaneous mean risks over the two centered subspaces.
    W=k*(A*(P-1/k)/(h-1)+B*(np.eye(k)-P)/(k-h))
    prob=np.ones(len(X))/len(X)
    for i in range(12000):
        M=X.T@(X*prob[:,None])
        inv=np.linalg.inv(M)
        obj=np.trace(inv@W)
        deriv=np.sum((X@(inv@W@inv))*X,axis=1)
        if deriv.max()/obj-1<1e-8:break
        prob*=np.sqrt(np.maximum(deriv,0))
        prob/=prob.sum()
    # Analytic comparator evaluated only after the free optimization.
    d=k/h-1
    p=max(0,(np.sqrt(A*d)-np.sqrt(B))/(np.sqrt(A*d)+d*np.sqrt(B)))
    exact=k*(A/(1+d*p)+B/(1-p))
    rel=obj/exact-1
    # Arbitrary design in the same information problem; no strictly better
    # member possible if max directional derivative meets Kiefer equivalence.
    mixed=float(prob[((tests@np.eye(h)[label])>0).sum(1)>1].sum())
    return dict(k=k,h=h,groups=A,within=B,p=p,tests=len(X),iters=i+1,candidate=exact,
           generic=obj,relative=rel,equiv_gap=deriv.max()/obj-1,cross_group=mixed)

def run():
    data=[solve(k,h,A,1) for k,h in [(4,2),(6,2),(6,3),(8,2),(8,4),(12,3)] for A in [.1,2.,8.,50.]]
    print('max gap',max(d['relative'] for d in data),max(d['equiv_gap'] for d in data),
          'iterations',max(d['iters'] for d in data))
    print(sorted(data,key=lambda d:-d['relative'])[:2])
    return data
if __name__=='__main__':
    Path(__file__).with_suffix('.json').write_text(json.dumps(run(),indent=2)+'\n',encoding='utf8')
