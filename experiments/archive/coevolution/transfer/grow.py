"""Synthetic study of directed credit programs. No language model is used.
Each chain is fresh. One binary outcome per task. No counterfactual replays.
"""
from pathlib import Path
import json
import numpy as np

K=8
SEED=2718
WORLDS=200
PAIR=64*600
EXT=8*1600
VALID=3200

def pm(rng,n):
    return 2*rng.integers(0,2,size=n,dtype=np.int8)-1

def noise(rng,m):
    return np.where(2*rng.random(len(m))<1+m,1,-1)

def links(rng,n):
    # E[V]=.5, E[W]=0, E[VW]=.5. L is a nuisance affecting the
    # intercept at stage two and one distracting action at stage three.
    x=pm(rng,n); y=pm(rng,n); w=pm(rng,n)
    v=np.where(w==1,1,pm(rng,n))
    return x,y,v,w,pm(rng,n)

def effects(env,world,p,q):
    a,b,k,trap=world
    x,y,v,w,l=env
    return np.where(p==a,x,np.where(p==b,y,0)),.5*v*np.where(q==b,x,np.where(q==a,-y,0))

def first(rng,world):
    # Pair proposals have zero prior information. Full ordered matrix,
    # including its diagonal. First reading and the orientation are fair.
    n=PAIR
    p,q=rng.integers(K,size=(2,n))
    env=links(rng,n); g1,g2=effects(env,world,p,q)
    A=pm(rng,n); y1=noise(rng,A*g1)
    sign=pm(rng,n); y2=noise(rng,.5*env[-1]+A*y1*sign*g2)
    pos=p*K+q
    scores=np.bincount(pos,weights=sign*y2,minlength=K*K)/np.maximum(1,np.bincount(pos,minlength=K*K))
    # Direction matters. Both signed orientations can be proposed, keeping
    # the larger estimated positive one. A held-out gate follows.
    return tuple(map(int,divmod(int(np.argmax(scores)),K)))

def trial(rng,world,p,q,mode,n,r=None,flip=False):
    # Independent continuations for estimation. The distribution above is
    # the training condition. flip reverses only the nuisance, never g.
    _,_,k,trap=world
    env=links(rng,n); g1,g2=effects(env,world,p,q)
    x,y,v,w,l=env
    h=rng.integers(K,size=n) if r is None else np.full(n,r)
    g3=np.where(h==k,.8*w,np.where(h==trap,l,0))
    a1=pm(rng,n); y1=noise(rng,a1*g1); P=a1*y1
    if mode=='coupled':
        # (.5,.25,.25,0) on (++,+-,-+,--): means .5 and mixed moment 0.
        row=rng.integers(4,size=n)
        u=np.where(row==2,-1,1)
        v2=np.where(row==3,-1,1)
    elif mode=='independent':
        u=noise(rng,.5*np.ones(n))
        v2=noise(rng,.5*np.ones(n))
    elif mode=='explore':
        u=pm(rng,n)
        v2=np.ones(n)
    elif mode=='corrected':
        u=noise(rng,.5*np.ones(n))
        # Inverse-propensity centered carry, scaled to [-1,1] and
        # randomized to one bit. Equal in law here to optimal coupling.
        v2=noise(rng,np.where(u>0,1/3,1))
    elif mode=='forget':
        u=pm(rng,n)
        v2=pm(rng,n)
    else:
        raise ValueError(mode)
    a2=P*u
    y2=noise(rng,(-.5 if flip else .5)*l+a2*g2)
    carrier=u*y2*v2
    test=pm(rng,n)
    y3=noise(rng,carrier*test*g3)
    score=test*y3
    means=np.bincount(h,weights=score,minlength=K)/np.maximum(1,np.bincount(h,minlength=K))
    return int(np.argmax(means)), float(y2.mean()), float(score.mean()),means

def run():
    rng=np.random.default_rng(SEED)
    obs={}
    def record(k,v): obs.setdefault(k,[]).append(float(v))
    for t in range(WORLDS):
        world=tuple(map(int,rng.choice(K,4,replace=False)))
        a,b,k,trap=world
        p,q=first(rng,world)
        record("first_ordered_pair", (p,q)==(a,b))
        # Independent confirmation on a new cohort. No triple information
        # reaches the choice of whether to keep this pair.
        g1,g2=effects((e:=links(rng,VALID)),world,p,q)
        u=pm(rng,VALID); arm=pm(rng,VALID)
        y1=noise(rng,arm*g1)
        y2=noise(rng,.5*e[-1]+arm*y1*u*g2)
        admit=(u*y2).mean()>0.1
        record("accepted",admit)
        for mode in ('coupled','independent','corrected','explore','forget'):
            pick,m2,_,means=trial(rng,world,p,q,mode,EXT)
            record(mode+"_second_signed_outcome",m2)
            record(mode+"_target_score",means[k])
            record(mode+"_trap_score",means[trap])
            record(mode+"_target_picked",admit and pick==k)
            record(mode+"_trap_picked",admit and pick==trap)
            # New independent samples for the chosen account, training then
            # nuisance flip. Scores estimate the signed third-task contrast.
            for flip in (False,True):
                _,_,score,_=trial(rng,world,p,q,mode,VALID,r=pick,flip=flip)
                record(mode+("_shift" if flip else "_fresh"),score*admit)
    return {k:dict(mean=float(np.mean(v)),sem=float(np.std(v,ddof=1)/np.sqrt(len(v)))) for k,v in obs.items()}

if __name__=='__main__':
    stats=dict(worlds=WORLDS,seed=SEED,ports=K,pair=PAIR,extension=EXT,confirmation=VALID,results=run())
    Path(__file__).with_suffix('.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    for k,v in stats["results"].items():print(k, round(v['mean'],5))