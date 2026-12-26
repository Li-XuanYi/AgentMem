"""Discover and execute an unknown joint memory function AFTER losing the actions.
Two source fields, two generations, identical discovery receipts, fresh outcomes.
Only the simulator knows the task function, positions and the effect orientation.
"""
import numpy as np
import json
from pathlib import Path
from scipy.linalg import hadamard
from itertools import product,combinations
H=12
M=16
DELTA=.9
WORLDS=100
PER=8192
SEED=1408

def candidates():
    # All balanced binary functions with zero response to either old field.
    # No target-specific templates. The two independent field views are old.
    z=np.arange(1<<M)[:,None]
    f=2*((z>>np.arange(M)[None,:])&1)-1
    a=f.reshape(-1,4,4)
    return f[((a.sum(axis=1)==0)&(a.sum(axis=2)==0)).all(axis=1)].astype(float)
BANK=candidates()
PUBLIC=hadamard(M).astype(np.int16)
def sign(rng,n):
    return 2*rng.integers(2,size=n,dtype=np.int8)-1

def world(rng):
    first=BANK[rng.integers(len(BANK))]
    second=rng.choice(BANK[BANK@first==0])
    table=np.stack([first,second])
    ends=rng.choice(np.arange(5,H),size=4,replace=False).reshape(2,2)
    sources=[[list(map(int,rng.choice(np.arange(5),size=3,replace=False)))+[int(e)] for e in pair] for pair in ends]
    return table,sources,sign(rng,2)

def signal(x,regime,sources):
    z=np.empty((2,len(x)),np.int8)
    for r in (0,1):
        rows=np.flatnonzero(regime==r)
        for j,s in enumerate(sources[r]):
            z[j,rows]=np.prod(x[np.ix_(rows,s)],axis=1,dtype=np.int8)
    return z[0],z[1]

def labels(rng,w,x,r):
    p,q=signal(x,r,w[1])
    side=(2*rng.random(len(x))<1+DELTA*(p+q)*.5).astype(int)
    choices=np.array([[np.flatnonzero(g<0),np.flatnonzero(g>0)] for g in w[0]])
    return choices[r,side,rng.integers(8,size=len(r))]

def outcomes(rng,w,x,r):
    p,q=signal(x,r,w[1])
    mean=DELTA*w[2][r]*(p-q)*.5
    y1=np.where(2*rng.random(len(x))<1+mean*(r==0),1,-1)
    y2=np.where(2*rng.random(len(x))<1+mean,1,-1)
    return np.stack([y1,y2])

def capture(rng,w,per,linked=True,leak=False):
    # A public schedule, and uniform shuffled hash row within each time.
    t=np.repeat(np.arange(H),per);n=len(t);idx=np.arange(n)
    k=np.concatenate([rng.permutation(np.arange(per)%M) for _ in range(H)])
    r=(rng.random(n)>=.61).astype(int)
    x=sign(rng,(n,H))
    other=sign(rng,(n,H))
    if linked:
        prefix=np.arange(H)[None,:]<t[:,None]
        other[prefix]=x[prefix]
    if leak:other=x.copy()
    z=labels(rng,w,other,r)
    s=x[idx,t]*other[idx,t]
    z0=labels(rng,w,x,r)
    y=outcomes(rng,w,x,r)
    # Hand back public schedule and different private logs for the ablations.
    # Neither x, other, nor r reaches the estimator.
    return (t,k),dict(full=(s,z),one_bit=s*PUBLIC[k,z],
        unsigned=z,terminal=z0),y

def estimate(schedule,rec,y,mode):
    t,k=schedule;per=len(t)//H
    def counts(col,value):
        return np.bincount(t*M+col,weights=value,minlength=H*M).reshape(H,M)/per
    if mode=='full':
        s,z=rec
        return counts(z,s*y)
    if mode=='one_bit':
        return counts(k,rec*y)@PUBLIC
    if mode=='unsigned':
        a=counts(rec,y)
        # Adjacent prefix means. The missing final mean is not observed.
        return np.vstack([a[1:]-a[:-1],np.zeros((1,M))])
    if mode=='terminal':
        return counts(rec,y)
    raise ValueError(mode)

def invent(matrix,old=None):
    f=BANK if old is None else BANK[(BANK@old)==0]
    scores=matrix@f.T
    t,k=np.unravel_index(scores.argmax(),scores.shape)
    return int(t),f[k].copy()

def apply(rng,w,program,n=2048):
    # One independent look-ahead per episode. No true labels supplied to policy.
    t,g=program
    r=(rng.random(n)>=.61).astype(int)
    x=sign(rng,(n,H))
    trial=sign(rng,(n,H));trial[:,:t]=x[:,:t]
    obs=labels(rng,w,trial,r)
    x[:,t]=trial[:,t]*g[obs]
    return outcomes(rng,w,x,r)[1].mean()

def truth(w):
    truth=np.zeros((2,H,M))
    for j in range(2):
        coef=[.61,.39][j]*DELTA**2/4*w[2][j]*w[0][j]/M
        for k,s in enumerate(w[1][j]):
            truth[j,s[-1]]=(-1)**k*coef
    return truth

def run():
    rng=np.random.default_rng(SEED)
    stats={}; example=None
    def rec(mode,key,value):
        stats.setdefault(mode,{}).setdefault(key,[]).append(float(value))
    for i in range(WORLDS):
        w=world(rng);target=truth(w)
        train=capture(rng,w,PER);hold=capture(rng,w,PER)
        other=capture(rng,w,PER,linked=False)
        for name in ('full','one_bit','unsigned','terminal','independent','freeze','stale'):
            shared,receipts,y=other if name=='independent' else train
            mode=name if name in ('one_bit','unsigned','terminal') else 'full'
            a,b=[estimate(shared,receipts[mode],u,mode) for u in y]
            t1,g1=invent(a)
            t2,g2=invent(b,None if name=='freeze' else g1)
            if name=='stale':t2=t1
            # All methods can use the same high-resolution, independent check.
            # Prevalidation threshold in signed reward units.
            score1=estimate(hold[0],hold[1]['full'],hold[2][0],'full')[t1]@g1
            score2=estimate(hold[0],hold[1]['full'],hold[2][1],'full')[t2]@g2
            passed=score1>.03 and score2>.03
            effect=target[1,t2]@g2
            correct=effect>.39*DELTA**2/4-1e-10
            rec(name,'first_recovered',target[0,t1]@g1>.61*DELTA**2/4-1e-10)
            rec(name,'second_recovered',correct)
            rec(name,'confirmed_second',passed and correct)
            rec(name,'accepted',passed)
            rec(name,'second_value',effect if passed else 0)
            rec(name,'total_value',sum(target[:,t2]@g2) if passed else 0)
            rec(name,'deployment_total',apply(rng,w,(t2,g2)) if passed else 0)
            # Evaluation isolates the previously uncredited component only.
            if name=='full' and example is None and passed and correct:
                example=dict(world=i,t1=t1,t2=t2,gate1=g1.astype(int).reshape(4,4).tolist(),
                    gate2=g2.astype(int).reshape(4,4).tolist(),score1=float(score1),score2=float(score2),
                    hidden_positions=w[1],hidden_direction=w[2].tolist())
        # An independent confirmation sample after the actual gate,
        # without shadow scores in the policy. See apply().
    return dict(seed=SEED,worlds=WORLDS,actions=H,receipts_per_position=PER,programs=len(BANK),
       per_generation_oracle=[.61*DELTA**2/4,.39*DELTA**2/4],
       stats={name:{k:[float(np.mean(x)),float(np.std(x,ddof=1)/np.sqrt(len(x)))] for k,x in v.items()} for name,v in stats.items()},
       example=example)

if __name__=='__main__':
    out=run()
    print(out['example'])
    for a,b in out['stats'].items():print(a,{k:round(v[0],4) for k,v in b.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
