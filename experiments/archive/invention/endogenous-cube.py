"""Learn a new role using only mandatory code and public design, no per-case tag."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from itertools import product
import numpy as np
from scipy.optimize import linprog
from pathlib import Path
import json

def compile_modes(m,t):
    # Solve the weighted atomic norm over all nonmandatory corners.
    # Each sign of an atom yields an alternative signed receipt.
    corners=np.array(list(product([0,1],repeat=m)))
    X=corners[:-1]; J=(1-X).sum(1)
    D=np.stack([X[:,j]==v for j in range(m) for v in [0,1]],axis=1)/m
    K=np.tile([t/m,1-t/m],m)/m
    opt=linprog(np.tile(np.sqrt(J),2),A_eq=np.hstack([D.T,-D.T]),b_eq=K,method='highs')
    assert opt.success
    lam=opt.x[:len(X)]-opt.x[len(X):]
    assert np.allclose(lam@D,K)
    active=np.flatnonzero(np.abs(lam)>1e-7)
    assert set(J[active])=={1,m}
    value=opt.fun**2/t
    assert np.isclose(value,((np.sqrt(m)-t)/(np.sqrt(m)-1))**2/t)
    weights=np.array([lam[J==j].sum() for j in (1,m)])
    freq=weights*np.array([1,-np.sqrt(m)])/opt.fun
    scale=weights/(freq*t/np.array([1,m]))
    assert np.isclose(np.sum(freq*scale**2*t/np.array([1,m])),value)
    return dict(m=m,t=t,terms=len(active),weights=weights.tolist(),
        frequencies=freq.tolist(),gain=scale.tolist(),risk=value)

def acquire(seed,config,eps,n,f):
    # Anonymous new cells i=0,...,7. The simulator computes the one-step
    # certificate on synthetic work; schedule has no case information.
    m=config['m'];t=config['t']
    rng=np.random.default_rng(seed)
    r=rng.integers(len(f),size=n)
    j=np.where(rng.random(n)<config['frequencies'][0],1,m)
    anomaly=rng.random(n)<eps
    actual=rng.integers(len(f),size=n)
    probe=anomaly&(actual==r)
    # If the mismatch is true use the selected arm. On no, use its complement.
    arm=np.where(probe,j,m+1-j)
    visible=rng.random(n)<t/arm
    # Each joint old query is made before the late result. Exactly m bits per case.
    code=np.full(n,2**m-1,int)
    code[(arm==m)&visible]=0
    pos=rng.integers(m,size=n)
    one=(arm==1)&visible
    code[one]-=1<<pos[one]
    asked=rng.integers(m,size=n)
    response=(code>>asked)&1
    # Novel records need opposite interventions on different latent groups.
    mean=np.where(anomaly,f[actual]*np.where(response==1,.45,-1.),0.)
    signed=np.where(2*rng.random(n)<1+mean,1,-1)
    # Learner cannot access actual, probe, anomaly, arm, asked or response.
    return r,j,code,signed

def infer(config,receipt,eps,k):
    r,j,code,y=receipt
    m=config['m'];t=config['t']
    # These nonmandatory codes can occur only for a matching violation.
    hit=(code!=2**m-1)&((code==0)==(j==m))
    factor=np.where(j==1,config['gain'][0],config['gain'][1])
    est=(np.bincount(r,weights=factor*hit*y,minlength=k)*k*k/(eps*len(r)))
    count=np.bincount(r,weights=hit,minlength=k)
    naive=np.bincount(r,weights=hit*y,minlength=k)/np.maximum(count,1)
    return est,naive,int(hit.sum())

def run():
    # No covariance matrix is estimated in the optimizer.
    designs=[compile_modes(m,t) for m in range(2,9) for t in (.125,.25,.50,.75,.9375)]
    c=compile_modes(3,.375)
    truth=1.45*(1-c['t']/3)-1
    assert np.isclose(truth,.26875)
    results=[]
    # Single newborn type. Two independent runs per condition: discovery, evaluation.
    for expected in [32,128,512,2048]:
        for eps in [.1,.01]:
            N=round(expected/eps)
            rng=np.random.default_rng([351,expected,int(eps*100)])
            # Exact multinomial grouping of the same simulator's exposed categories.
            p=np.array(c['frequencies'])*c['t']/np.array([1,3])
            val=np.array([-.03333333333333333,-1])
            rates=np.r_[eps*p*(1+val)/2,eps*p*(1-val)/2,1-eps*p.sum()]
            cnt=rng.multinomial(N,rates,size=12000)
            signs=cnt[:,:2]-cnt[:,2:4]
            exact=signs@np.array(c['gain'])/(eps*N)
            simple=signs.sum(1)
            def agreement(x):return float(np.mean((x>0)+.5*(x==0)))
            results.append(dict(eps=eps,n=N,expected=expected,estimated=exact.mean(),
              correct=agreement(exact),positive=agreement(simple),
              empirical_scaled_variance=exact.var(ddof=1)*N*eps,
              predicted=c['risk']-eps*truth**2))
    roles=[]
    for k in [4,8]:
        eps=.04
        n=150000
        for z in range(80):
            rng=np.random.default_rng([301,z,k])
            f=rng.permutation(np.tile([-1,1],k//2))
            d,p,events=infer(c,acquire([302,z,k],c,eps,n,f),eps,k)
            # Anonymous identity rule created after the archive is closed.
            h=np.where(d>=0,1,-1);base=np.where(p>=0,1,-1)
            v,_,_=infer(c,acquire([303,z,k],c,eps,n,f),eps,k)
            approve=np.mean(h*v)>.08
            roles.append(dict(k=k,w=z,approve=bool(approve),events=events,
              score=float(np.mean(d*f)),agreement=float(np.mean(f==h)),simple=float(np.mean(f==base)),
              conditional_success=.5+.5*truth*float(np.mean(h*f))*approve))
    for k in [4,8]:
        print(k,{field:round(np.mean([row[field] for row in roles if row['k']==k]),4)
            for field in ['approve','events','score','agreement','simple','conditional_success']})
    print(c)
    print([(s['expected'],s['eps'],round(s['correct'],4),round(s['positive'],4)) for s in results])
    return dict(c=c,truth=truth,designs=designs,single=results,roles=roles)
if __name__=='__main__':
    Path(__file__).with_suffix('.json').write_text(json.dumps(run(),indent=2)+'\n',encoding='utf8')
