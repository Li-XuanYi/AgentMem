"""Discover an informative past graph using old, independently signed tasks.
No future labels or oracle family indicator enter the structure choice.
"""
from pathlib import Path
import json
import numpy as np
from graphs import design,ext,multiply
from dynamic import ROOT,pm,analyze
from functools import lru_cache
W=200
N=2048
SEED=362
MENU=[11,14]
OPTIONS=list(range(16,32))

def latent(rng,n,k,sign):
    # Only the hidden environment knows which family is informative.
    mass=rng.random(n)
    b=np.zeros((6,n),dtype=np.int8); g=pm(rng,(6,n))
    g[:4,mass<.10]=1
    for lo,hi,s in ((.1,.3,11),(.3,.5,14)):
        select=(mass>=lo)&(mass<hi);g[4,select]=multiply(g[:4,select],s)
    predecessor,terms=(14,(0,2,12,14)) if k in (20,21) else (11,(0,1,2,3))
    choice=rng.integers(0,4,n)
    for i,T in enumerate(terms):
        ix=np.flatnonzero((mass>=.5)&(choice==i));q=k
        for j,mask in enumerate(ROOT+[predecessor]):
            if (T>>j)&1:q^=mask
        assert (q&(T<<1))==(T<<1)
        g[5,ix]=sign*(1 if i in (0,3) else -1)*multiply(g[:5,ix],q)
        for j in range(4):
            if (T>>j)&1:
                b[j+1,ix]=g[j+1,ix];g[j+1,ix]=0
    return b,g

def batch(rng,world,plan,deploy=None,n=N):
    k,h=world
    R,x,p,q=plan
    b,g=latent(rng,n,k,h)
    index=rng.choice(len(p),size=n,p=p)
    U=x[:,index]
    D=np.zeros_like(g);Y=D.copy()
    for t in range(6):
        if 0<t<=len(R):
            a=U[t-1]*multiply(D,R[t-1])
        elif t==5 and deploy is not None:
            s,sgn=deploy
            u=np.where(rng.random(n)<.5*(1+sgn*q[s][1][index]),1,-1)
            a=u*multiply(D,s)
        else:a=pm(rng,n)
        Y[t]=b[t]+a*g[t]
        D[t]=Y[t]*a
    score={s:float(np.mean(est[index]*multiply(D,s)*D[5])) for s,(_,_,est) in q.items()}
    return score,Y

@lru_cache(None)
def build(s,proposal):
    R=ROOT+[s]
    a,x,p=design(R,[proposal],[.5]*4)
    q=analyze(R,(x,p),OPTIONS)
    return a,(R,x,p,q)

def compare(rng,world,plans,deploy=None):
    trials=[batch(rng,world,plan,deploy,n=N//len(plans)) for plan in plans]
    out={}
    for s in OPTIONS:
        w=[]
        for _,_,p,q in plans:
            inv=p@(q[s][2]**2)
            w.append(1/inv if inv>0 else 0)
        out[s]=sum(v*r[0][s] for v,r in zip(w,trials))/sum(w) if sum(w)>0 else 0.
    return out,np.concatenate([r[1] for r in trials],axis=1)

def pilot():
    rng=np.random.default_rng(SEED)
    a,x,p=design(ROOT,list(range(1,16)),[.5]*3)
    estimates=analyze(ROOT,(x,p),list(range(1,16)))
    estimates[0]=(1,None,np.ones(len(p)))
    # A4 is independently randomized in discovery, so marginalize D4
    # with E[D4|history,Z]=g4. All 16 fifth reads share these logs.
    boot=(ROOT,x,p,{k:estimates[k-16] for k in OPTIONS})
    data={}
    def log(m,k,v):data.setdefault(m,{}).setdefault(k,[]).append(float(v))
    caps={str(s):[float(build(s,j)[0]) for j in OPTIONS] for s in MENU}
    for i in range(W):
        family=i%2
        active=20 if family==0 else 30
        needed=11 if family==0 else 14
        def draw():
            return (int(active+rng.integers(2)),int(2*rng.integers(2)-1))
        prior=draw();current=draw()
        boot_scores,_=batch(rng,prior,boot)
        best=max(OPTIONS,key=lambda j:abs(boot_scores[j]))
        choice=max(MENU,key=lambda s:build(s,best)[0])
        for mode,s in [('adaptive',choice),('fixed_11',11),('fixed_14',14),('random',int(rng.choice(MENU))),('mix',0)]:
            plans=[build(m,best)[1] for m in (MENU if s==0 else [s])]
            z,_=compare(rng,current,plans)
            pick=max(OPTIONS,key=lambda j:abs(z[j]))
            sign=1 if z[pick]>0 else -1
            val,_=compare(rng,current,plans)
            ok=val[pick]*sign>.04
            _,Y=compare(rng,current,plans,(pick,sign) if ok else None)
            log(mode,'prior_hit',best==prior[0])
            log(mode,'matched_graph',s==needed if s else .5)
            log(mode,'right_signed_read',ok and (pick,sign)==current)
            log(mode,'false_accept',ok and (pick,sign)!=current)
            log(mode,'four_signed',Y[4].mean())
            log(mode,'five_signed',Y[5].mean())
            log(mode,'selected_11_in_family_'+str(family),s==11 if s else .5)
    return dict(seed=SEED,n=N,worlds=W,strengths=caps,
                results={m:{k:[float(np.mean(z)),float(np.std(z,ddof=1)/np.sqrt(len(z)))] for k,z in v.items()} for m,v in data.items()})

if __name__=='__main__':
    out=pilot()
    print(out['strengths'])
    for m,v in out['results'].items():print(m,{k:round(a[0],4) for k,a in v.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')