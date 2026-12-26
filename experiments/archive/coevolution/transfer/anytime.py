"""Streaming prefix sampler and an explicit failure outside the model."""
from pathlib import Path
import json
import numpy as np

N=120000
D=64
SEED=203

def draw(w,seed):
    rng=np.random.default_rng(seed)
    r=np.abs(rng.normal(size=N));v=1.
    a=np.zeros((len(w),N),np.float32)
    for i,t in enumerate(w):
        assert t*t<=v+1e-13
        z=rng.normal(size=N)
        if v>0:z=r*t/v+np.sqrt(max(0,1-t*t/v))*z
        a[i]=np.where(z<0,-1,1)
        r-=t*z;v-=t*t
    return a

if __name__=='__main__':
    j=np.arange(1,D+1)
    k=np.floor(np.log2(j))
    w=np.sqrt(6)/(np.pi*(1+k)*np.sqrt(2.**k))
    a=draw(w,SEED)
    assert np.array_equal(draw(w[:17],SEED),a[:17])
    alpha=2*np.arcsin(w)/np.pi
    err=np.abs(a.mean(axis=1)-alpha)
    pair=np.abs(a@a.T/N-np.eye(D))
    assert max(err)<.02 and pair.max()<.02
    # Violating the fixed kernel: A0 is fair and Y0=A0 makes D0=1.
    # A1=U1 and Y1=A1 give D1=1, hence A2=U2. If Y2 looks
    # back at A1 with no direct action effect, D0 D1 D2=U1 U2.
    # For the length-3 optimal law choose a random single minus with
    # total probability .75, and +++ otherwise. E U1 U2 U3 = -.5.
    law=np.array([[1,1,1],[-1,1,1],[1,-1,1],[1,1,-1]])
    assert np.allclose(law.T@law/4,np.eye(3))
    violation=np.mean(np.prod(law,axis=1))
    assert violation==-.5
    report=dict(n=N,d=D,seed=SEED,prefix_equal=True,max_mean_error=float(err.max()),
        max_pair_error=float(pair.max()),alpha_first_last=[alpha[0],alpha[-1]],
        forbidden_carryover_prediction=0,forbidden_carryover_actual=float(violation))
    print(report)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')