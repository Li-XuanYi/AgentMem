"""Direct primal and dual checks of the two risks for mixed concept/point programs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.linalg import null_space

def verify(k,h):
    blocks=np.repeat(np.eye(h),k//h,axis=0)
    PB=blocks@blocks.T*h/k-np.ones((k,k))/k
    PW=np.eye(k)-blocks@blocks.T*h/k
    if k<=12:
        masks=np.array(list(product([0,1],repeat=k)))[1:]
        sz=masks.sum(1)
        tb=k*np.sum((masks@PB)**2,1)/sz
        tw=k*np.sum((masks@PW)**2,1)/sz
        slack=k-h*tb/(h-1)-tw
        assert np.min(slack)>-1e-9
        pure=((masks@blocks)>0).sum(1)==1
        assert np.array_equal(abs(slack)<1e-8,pure)
    rows=[]
    for p in (0,.03,.125,.25,.5,.75,.875,.97,.99,1):
        A=np.vstack([np.eye(k),blocks.T])
        budget=np.r_[np.full(k,(1-p)/k),np.full(h,p/h)]
        fB=k/(1-p+p*k/h);fW=k/(1-p) if p<1 else None
        B=np.vstack([PB,(blocks.T@PB)*h/k])*fB
        assert np.allclose(A.T@(B*budget[:,None]),PB)
        def score(C):
            # Worst normalized direction in this subspace, base cost C=1.
            G=C.T@((A.sum(1)*budget)[:,None]*C)
            return float(np.linalg.eigvalsh(G)[-1])
        vB=score(B)
        assert np.isclose(vB,fB)
        if p<1:
            W=np.vstack([PW,np.zeros((h,k))])*fW
            assert np.allclose(A.T@(W*budget[:,None]),PW)
            vW=score(W)
            assert np.isclose(vW,fW) and np.isclose(h/vB+(k-h)/vW,1)
        else:
            assert np.linalg.matrix_rank(A[budget>0])==h
            vW=None
        rows.append(dict(p=p,between=vB,within=vW))
    return dict(k=k,h=h,risks=rows,checked_masks=2**k-1 if k<=12 else 0)

if __name__=='__main__':
    data=[verify(k,h) for k in [4,6,8,9,10,12,16,32,64] for h in range(2,k) if k%h==0]
    print(len(data),sum(c['checked_masks'] for c in data),sum(len(c['risks']) for c in data))
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
