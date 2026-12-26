"""Nonlinear policies compiled from aggregate production counts.
An episode emits one outcome. The learner sees neither X nor the reward law.
NumPy, CPU. The equality checks use bit-exact arithmetic modulo 3.
"""
from pathlib import Path
from itertools import combinations, permutations, product
import json
import numpy as np

p=3; b=6
X=np.array(list(product(range(p),repeat=b)),dtype=np.int16)
Z=X.sum(1)%3
perms=np.array(list(permutations(range(3))))
A=[];B=[];T=[];schedules=[]
for i in range(b):
    rem=[j for j in range(b) if j!=i]
    for k in (1,2):
        for S in combinations(rem,k):
            if k==1 and i>min(S):continue
            A.append(i);B.append([int(j in S) for j in range(b)])
            T.append([int(j in rem and j not in S) for j in range(b)])
            schedules.append((i,S))
A=np.array(A);B=np.array(B);T=np.array(T)
assert len(A)==75
def canonical(w):
    v=(np.array(w)-w[0])%3
    if not v.any():return None
    return tuple(int(t) for t in v*v[v!=0][0]%3)
keys=sorted({canonical(w) for w in product(range(3),repeat=5)}-{None})
types=[tuple(sorted(np.bincount(w,minlength=3),reverse=True)) for w in keys]
order=sorted(range(40),key=lambda i: (types[i]==(2,2,1),min(types[i])>0))
W=np.zeros((6,40,6),np.int16)
for i in range(6):
    W[i][:,[j for j in range(6) if j!=i]]=np.array(keys)[order]
assert [sum(1 for i in order if f(types[i])) for f in
        (lambda t:min(t)==0,lambda t:t==(3,1,1),lambda t:t==(2,2,1))]==[15,10,15]
freq=np.zeros((729,),int)
for i,s,t in zip(A,B,T):
    ok=np.all(X[:,s==1]==X[:,s==1][:,[0]],axis=1)&np.all(X[:,t==1]==X[:,t==1][:,[0]],axis=1)
    freq+=ok
assert (freq==0).sum()==90 and (freq==1).sum()==450
labels=9*Z+3*X[:,A].T+(B@X.T)%3
rows=(W@X.T)%3
# For a fitted reward, compute the value on every candidate conditional fiber.
lookup=np.argsort(9*Z+3*X.T[:,None,:]+rows,axis=-1).reshape(6,40,3,3,3,27)
def synthesize(table):
    # axes: privileged early slot, direction, z, a, u, application d
    vals=table[lookup].mean(axis=-2)
    options=np.stack([vals[...,perm,range(3)].mean(-1) for perm in perms],-1)
    pi=options.argmax(-1); scores=options.max(-1).mean(2)
    def pick(n,adaptive):
        s=scores[:,:n]
        if adaptive:
            k=s.argmax(1);i=int(s.max(1).mean(1).argmax())
            k=k[i]
        else:
            i,k=np.unravel_index(s.mean(2).argmax(),s.shape[:2]);k=np.full(3,k)
        return dict(i=int(i),k=k.tolist(),codes=pi[i,k,:,range(3)].tolist())
    return {name:pick(n,ad) for name,n,ad in [('single',15,False),('binary',15,True),
        ('one_row',25,False),('safe',25,True),('unchecked',40,True)]}
def use(rule):
    i=rule['i'];a=X[:,i]
    u=rows[i,np.array(rule['k'])[a],np.arange(len(a))]
    return u[:,None]==perms[np.array(rule['codes'])[a,Z]]
def value(true,rule):
    idx=use(rule);assert idx.sum(1).min()==idx.sum(1).max()==1
    return float(true[idx].mean())
def env(rng,kind):
    i=int(rng.integers(6));k=rng.choice(np.arange(15,25),3,replace=False)
    true=dict(i=i,k=k.tolist(),codes=rng.integers(6,size=(3,3)).tolist())
    if kind=='structured':
        # Not a deterministic equality oracle. Hidden extra variation is not learnable.
        drift=((X@rng.permutation([0,0,1,1,2,2]))%3-1)[:,None]
        return .12+.76*use(true)+.09*drift,true
    return rng.random((729,3)),None
def draw_free(rng,s,target):
    # s is an indicator over coordinates, per job. Set one nonzero pivot.
    u=rng.integers(3,size=s.shape,dtype=np.int16)*s
    j=s.argmax(1)
    assert np.all(s.max(1)==1)
    u[np.arange(len(j)),j]+=(target-u.sum(1))%3
    return u%3
def execute(rng,i,a,s,t,u,z,early,extra=None):
    n=len(a);idx=np.arange(n)
    # Two full blocks of independent rotations/reflections. Environment owns sign and trans.
    sign=np.ones((n,6),np.int16);trans=np.zeros_like(sign)
    orient=np.ones_like(sign);dt=np.zeros(n,np.int16)
    ds=u.astype(np.int16).copy() if early else dt.copy()
    first=s.argmax(1)
    for _ in range(2):
        for j in range(6):
            h=rng.integers(2,size=n,dtype=np.int16)*2-1
            c=rng.integers(3,size=n,dtype=np.int16)
            sign[:,j]*=h;trans[:,j]=(h*trans[:,j]+c)%3
            orient[:,j]*=np.where((s[:,j]!=0)|(t[:,j]!=0),h,1)
            ds=(ds+s[:,j]*orient[:,j]*c)%3
            dt=(dt+t[:,j]*orient[:,j]*c)%3
            if early:
                # Fix the sign of the first S position. Early coordinates have no live sign.
                k=orient[idx,first]
                ds=(ds*k)%3
                orient=np.where(s==1,orient*k[:,None],orient)
    # z and the deployment target u are first used after the updates.
    if extra is None:
        y=draw_free(rng,s,ds)+draw_free(rng,t,z-a-u+dt)
        out=y*orient%3
    else:
        j,v=extra
        # general row s, old row t. Subtract both early contributions.
        right=((u+ds)%3,(z-a-v+dt)%3)
        live=t.astype(bool)
        j1=t.argmax(1);j2=(live & (s!=s[idx,j1,None])).argmax(1)
        assert np.all(s[idx,j2]!=s[idx,j1])
        y=rng.integers(3,size=s.shape,dtype=np.int16)*t
        f=(right[0]-(s*y).sum(1))%3;g=(right[1]-y.sum(1))%3
        h=((f-s[idx,j2]*g)*(s[idx,j1]-s[idx,j2]))%3
        y[idx,j1]+=h;y[idx,j2]+=g-h
        out=y*orient%3
    x=(sign*(out-trans))%3
    x[idx,i]=a
    if extra is not None:x[idx,j]=v
    assert np.all((x*s).sum(1)%3==u%3) and np.all(x.sum(1)%3==z)
    return x
def logging(seed,R,n):
    rng=np.random.default_rng(seed);sums=np.zeros((75,27,3),float)
    for start in range(0,n,16384):
        size=min(n-start,16384)
        plan=rng.integers(75,size=size);a,u,z,d=rng.integers(3,size=(4,size))
        x=execute(rng,A[plan],a,B[plan],T[plan],u,z,True)
        Y=rng.random(size)<R[x@3**np.arange(5,-1,-1),d]
        np.add.at(sums,(plan,9*z+3*a+u,d),Y-.5)
    return sums
def read(sums,n):
    # The sole cross-job record is counts indexed by plan, z, a, u and d.
    aggregate=sums[np.arange(75)[:,None],labels].sum(0)*(75*81/n)
    spec=np.fft.fftn(aggregate.reshape((3,)*7),axes=tuple(range(6))).reshape(729,3)
    spec[freq==0]=0;spec/=np.maximum(freq,1)[:,None]
    return .5+np.fft.ifftn(spec.reshape((3,)*7),axes=tuple(range(6))).real.reshape(729,3)
def project(R):
    agg=np.zeros((75,27,3))
    for j,k in enumerate(labels):np.add.at(agg[j],k,(R-.5)/27)
    return read(agg,75*81)
def deploy(seed,rule,R,n=4096):
    rng=np.random.default_rng(seed);index=np.arange(n);i=rule['i']
    a,v,z,d=rng.integers(3,size=(4,n))
    w=W[i,np.array(rule['k'])[a]]
    # extra pivot is committed prior to z,d; rank must still be two.
    j=np.empty(n,int)
    for h in range(3):
        row=W[i,rule['k'][h]]
        j[a==h]=next(j for j in range(6) if j!=i and len(set(np.delete(row,[i,j])))>1)
    s=w.copy();s[index,j]=0
    t=np.ones_like(w);t[:,i]=0;t[index,j]=0
    target=perms[np.array(rule['codes'])[a,z],d]
    x=execute(rng,i,a,s,t,target-v*w[index,j],z,False,(j,v))
    assert np.all((w*x).sum(1)%3==target)
    y=rng.random(n)<R[x@3**np.arange(5,-1,-1),d]
    return int(y.sum())
def trial(seed,kind,n):
    rng=np.random.default_rng(seed)
    R,hidden=env(rng,kind)
    optimal=synthesize(R)
    oracle={k:value(R,v) for k,v in optimal.items()}
    off=project(R);cert=synthesize(off)
    curves={k:value(R,v) for k,v in cert.items()}
    assert max(abs(oracle[k]-curves[k]) for k in oracle if k!='unchecked')<1e-10
    sums=logging(seed+7000,R,n)
    predicted=synthesize(read(sums,n))
    achieved={k:value(R,v) for k,v in predicted.items()}
    policy=predicted['safe']
    return dict(seed=seed,environment=kind,trials=n,old=float(R.mean()),oracle=oracle,
                population=curves,achieved=achieved,new=policy,hidden=hidden,
                observed=deploy(seed+9000,policy,R),served=4096,
                rows=len(set(policy['k'])),ternary=sum(i>=15 for i in policy['k']))
if __name__=='__main__':
    logs=[trial(seed,k,n) for k in ['structured','arbitrary'] for seed in range(62310,62318)
          for n in (24300,97200)]
    summary=[]
    for k in ['structured','arbitrary']:
        for n in (24300,97200):
            R=[a for a in logs if a['environment']==k and a['trials']==n]
            out={l:{j:float(np.mean([x[l][j] for x in R])) for j in R[0][l]}
                  for l in ['achieved','oracle','population']}
            out.update(kind=k,n=n,old=float(np.mean([x['old'] for x in R])),
                       observed=sum(x['observed'] for x in R),served=sum(x['served'] for x in R),
                       ternary=sum(x['ternary'] for x in R),rows=sum(x['rows'] for x in R))
            print(out);summary.append(out)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=summary,logs=logs),
        indent=2),encoding='utf8')
