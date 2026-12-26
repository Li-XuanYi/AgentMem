"""Anonymous probe streams. The controller gets ONLY signed draws and opaque symbols.
All synthetic. Simulator, learner and on-policy execution below use disjoint interfaces.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import json

K=5                   # consecutive legal audit positions, unknown active subset
U=6                   # observed alphabet is 2*U anonymous symbols per position
M=2*U
W=160
SEED=70341
ETA=.90
BETA=.93
NA=6144
NB=640
NV=1024
NT=4096

def pm(rng,shape):
    return rng.integers(0,2,size=shape,dtype=np.int8)*2-1

def pattern(rng):
    a=pm(rng,U)
    # Equal-sized disagreement and agreement regions. No semantic labels.
    b=a.copy();b[rng.choice(U,U//2,replace=False)]*=-1
    return np.stack([a,b])

def generate(rng):
    # Time order is physical. The learner is NOT told which times matter.
    idx=tuple(sorted(map(int,rng.choice(K,3,replace=False))))
    return (idx,rng.permutation(np.arange(U)%2),pm(rng,U),pattern(rng),
            pattern(rng),np.stack([rng.permutation(M) for _ in range(K)]))

def simulate(rng,w,n,stage,controller=None,noise=0.):
    ids,groups,orient,base,extension,code=w
    # Opaque case state, inaccessible to policy and estimator.
    u=rng.integers(0,U,size=(n,K));hidden=pm(rng,(n,K))
    trial=pm(rng,(n,K));switch=pm(rng,(n,K))
    noise_mask=np.where(rng.random((n,K))<(1+BETA)/2,1,-1)
    link=np.where(rng.random((n,K))<noise,pm(rng,(n,K)),hidden)
    z=code[np.arange(K)[None,:],2*u+((link*trial*noise_mask)>0)]
    # At selected last decision, controller gets earlier signs but not its
    # own (not yet realized) sign, nor the verification or any future label.
    if controller is not None:
        last,rule=controller
        decision=rule(z[:,:last+1],switch[:,:last])
        assert set(np.unique(decision))<={-1,1}
        switch[:,last]=decision
    action=trial*switch
    i,j,k=ids
    cl=groups[u[:,i]]
    target=orient[u[:,i]]*base[cl,u[:,j]]
    if stage==2:target=target*extension[cl,u[:,k]]
    mean=ETA*target*np.prod((action*hidden)[:,ids[:stage+1]],axis=1)
    y=np.where(2*rng.random(n)<1+mean,1,-1)
    return z,switch,y,mean

def pair_symbol(z,s,ij,last=True):
    i,j=ij
    return z[:,i]*M+z[:,j],s[:,i]*(s[:,j] if last else 1)

def counts(sym,reward,m):
    return np.bincount(sym,weights=reward,minlength=m)

def fit_symbol(sym,reward,m):
    return np.where(counts(sym,reward,m)>=0,1,-1)

def score(a,g):
    return float(np.mean(a*g))

def learn_first(data):
    z,s,y=data[:3];n=len(y);mid=n//2
    cand=[]
    for r in (1,2):
        for ids in combinations(range(K),r):
            if r==1:idx,t=z[:,ids[0]],s[:,ids[0]]
            else:idx,t=pair_symbol(z,s,ids)
            g=fit_symbol(idx[:mid],(t*y)[:mid],M**r)
            verify=score((t*y)[mid:],g[idx[mid:]])
            cand.append((verify,ids,idx,t))
    value,ids,idx,t=max(cand,key=lambda a:a[0])
    if len(ids)!=2 or value<.18:return None
    A=fit_symbol(idx,t*y,M**2).reshape(M,M)
    # Compile signed continuation functions. Histories with identical maps
    # share a state. A sign reversal is factored out explicitly.
    normalized=A*A[:,0,None]
    rows,cl=np.unique(normalized,axis=0,return_inverse=True)
    cl=cl.ravel()
    assert np.array_equal(A,A[:,0,None]*rows[cl])
    return ids,A,cl,value

def prefix_program(first,z,s):
    (i,j),A,cl,_=first
    return cl[z[:,i]],s[:,i]*s[:,j]*A[z[:,i],z[:,j]]

def stage_two(first,data,mode):
    z,s,y=data[:3];ids,A,cl,_=first
    i,j=ids
    if j>=K-1:return None
    if mode=='flat':
        allids=list(combinations(range(K),3))
    else:
        allids=[(i,j,k) for k in range(j+1,K)]
    mid=len(y)//2
    candidates=[]
    for a,b,k in allids:
        if mode in ('flat','flat_known'):
            idx=(z[:,a]*M+z[:,b])*M+z[:,k]
            t=s[:,a]*s[:,b]*s[:,k];n=M**3
        else:
            cls,bit=prefix_program(first,z,s)
            if mode=='no_class':cls=np.zeros(len(y),int);n=M
            elif mode=='raw':cls=z[:,i];n=M*M
            else:n=(cl.max()+1)*M
            idx=cls*M+z[:,k];t=bit*s[:,k]
        g=fit_symbol(idx[:mid],(t*y)[:mid],n)
        val=score((t*y)[mid:],g[idx[mid:]])
        candidates.append((val,a,b,k,idx,t,n))
    _,a,b,k,idx,t,n=max(candidates,key=lambda u:u[0])
    H=fit_symbol(idx,t*y,n)
    def execute(z,s):
        if mode in ('flat','flat_known'):
            return s[:,a]*s[:,b]*H[(z[:,a]*M+z[:,b])*M+z[:,k]]
        cls,bit=prefix_program(first,z,s)
        if mode=='no_class':cls=np.zeros(len(bit),int)
        elif mode=='raw':cls=z[:,i]
        return bit*H[cls*M+z[:,k]]
    return (k,execute),(a,b,k),H

def fixed_second(first):
    (i,j),A,cl,_=first
    return j,lambda z,s:s[:,i]*A[z[:,i],z[:,j]]

def check(data,ctrl):
    z,s,y=data[:3];t,rule=ctrl
    a=rule(z[:,:t+1],s[:,:t])
    return float(np.mean(a*s[:,t]*y))

def run():
    stat={};ex=None
    def add(label,key,v):stat.setdefault(label,{}).setdefault(key,[]).append(float(v))
    for rep in range(W):
        rng=np.random.default_rng([SEED,rep]);w=generate(rng)
        first=learn_first(simulate(rng,w,NA,1))
        assert first is not None
        (i,j),A,cl,v=first
        val1=check(simulate(rng,w,NV,1),fixed_second(first))
        add('first','positions',w[0][:2]==(i,j));add('first','score',val1)
        add('first','classes',cl.max()+1);add('first','accepted',val1>.15)
        train=simulate(rng,w,NB,2);valid=simulate(rng,w,NV,2)
        for mode in ('reuse','no_class','raw','flat_known','flat','frozen'):
            fit=stage_two(first,train,mode) if mode!='frozen' else None
            if fit is None:ctrl=fixed_second(first);group=(i,j);weights=None
            else:ctrl,group,weights=fit
            val=check(valid,ctrl)
            admit=val>.15 and val1>.15
            # Paired deployment random numbers across arms. On rejection go fair.
            env=np.random.default_rng([SEED,rep,909])
            _,_,y,mu=simulate(env,w,NT,2,ctrl if admit else None)
            add(mode,'match_group',group==w[0])
            add(mode,'admitted',admit)
            add(mode,'validation',val)
            add(mode,'signed',y.mean());add(mode,'success',np.mean(y>0))
            add(mode,'simulator_mean',mu.mean())
            if mode=='reuse':
                stress=np.random.default_rng([SEED,rep,909])
                _,_,yy,_=simulate(stress,w,NT,2,ctrl if admit else None,noise=1.)
                add(mode,'broken_shared_state',np.mean(yy>0))
                if ex is None and fit is not None:
                    ex=dict(world=rep,block1=[i,j],block2=group,table1=A.tolist(),
                        sign_classes=cl.tolist(),table2=weights.reshape(-1,M).tolist(),
                        validation=[val1,val])
        # Single probe, already-learned pair, and any wrong group are
        # provably blind here, regardless of fresh sample count.
    stats={k:{a:[float(np.mean(v)),float(np.std(v,ddof=1)/np.sqrt(W))] for a,v in row.items()}
           for k,row in stat.items()}
    pair={k:[float(np.mean(z)),float(np.std(z,ddof=1)/np.sqrt(W))]
          for k in stat if k!='first' for z in [np.subtract(stat['reuse']['success'],stat[k]['success'])]}
    return dict(seed=SEED,worlds=W,positions=K,alphabet=M,train1=NA,train2=NB,confirm=NV,
          deploy=NT,ETA=ETA,BETA=BETA,oracle2_success=(1+ETA*BETA**3)/2,
          results=stats,paired_advantage=pair,executable_example=ex)

if __name__=='__main__':
    out=run()
    for k,item in out['results'].items():print(k,{j:round(z[0],4) for j,z in item.items()})
    print('paired',out['paired_advantage'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
