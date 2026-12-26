"""A bounded rolling window and a versioned receipt store over interleaved jobs.
External jobs are synthetic read-only binary checks. No language model used.
"""
from collections import deque
from pathlib import Path
import json
import numpy as np
from graphs import design
from dynamic import ROOT,analyze
from switch import batch,latent,OPTIONS,build,MENU
N=8192

def learn(rng,prior,current):
    _,x,p=design(ROOT,list(range(1,16)),[.5]*3)
    q=analyze(ROOT,(x,p),list(range(1,16)))
    q[0]=(1,None,np.ones(len(p)))
    boot=(ROOT,x,p,{k:q[k-16] for k in OPTIONS})
    values,_=batch(rng,prior,boot,n=N)
    target=max(values,key=lambda s:abs(values[s]))
    s=max(MENU,key=lambda m:build(m,target)[0])
    _,plan=build(s,target)
    score,_=batch(rng,current,plan,n=N)
    k=max(score,key=lambda m:abs(score[m]))
    h=1 if score[k]>0 else -1
    valid,_=batch(rng,current,plan,n=N)
    assert h*valid[k]>.04
    return plan[:3]+(k,h*plan[3][k][1])

def action(plan,t,d,j,z):
    R,x,p,k,w=plan
    if t==0:return 1 if z<.5 else -1
    mask=R[t-1] if t<5 else k
    u=int(x[t-1,j]) if t<5 else (1 if 2*z<1+w[j] else -1)
    return -u if (mask&d).bit_count()%2 else u

def run(pause):
    rng=np.random.default_rng(174)
    versions=[learn(rng,(20,1),(21,-1)),learn(rng,(31,-1),(30,1))]
    n=N*2
    row=[rng.choice(len(plan[2]),size=N,p=plan[2]) for plan in versions]
    # Only the simulated verifier owns the latent tables.
    pairs=[latent(rng,N,21,-1),latent(rng,N,30,1)]
    b,g=[np.concatenate(y,axis=1) for y in zip(*pairs)]
    draws=rng.random((6,n))
    def verify(i,t,a):return int(b[t,i]+a*g[t,i])
    # Stateless reference with full transcript by job, used only for testing.
    direct=np.empty((6,n),dtype=np.int8)
    for i in range(n):
        v=i//N;j=row[v][i%N];d=0
        for t in range(6):
            a=action(versions[v],t,d,j,draws[t,i])
            y=verify(i,t,a)
            direct[t,i]=a
            if a*y<0:d|=1<<t

    active={i:[i//N,int(row[i//N][i%N]),0] for i in range(n)}
    buffer=deque(maxlen=32)
    pending={};tick=0;peak=0;minimum=10**9;duplicates=0;bad=0;success=[]
    for t in range(6):
        for i in range(n):
            v,j,d=active[i]
            a=action(versions[v],t,d,j,draws[t,i])
            bad+=int(a!=direct[t,i])
            pending[(i,t)]=(v,a,tick)
            buffer.append(('dispatch',i,t));tick+=1
        peak=max(peak,len(pending))
        for r in range(pause):
            buffer.append(('other',r));tick+=1
        # All old-version jobs remain pinned even after the new version starts.
        order=list(map(int,rng.permutation(n)))
        for i in order+order[:13]:
            key=(i,t)
            if key not in pending:
                duplicates+=1;continue
            v,a,start=pending.pop(key)
            assert active[i][0]==v
            y=verify(i,t,a)
            minimum=min(minimum,tick-start-1)
            if pause:assert ('dispatch',i,t) not in buffer
            if a*y<0:active[i][2]|=1<<t
            if t==5:success.append(y==1)
            buffer.append(('outcome',i,t,y));tick+=1
    assert not pending and bad==0 and duplicates==78
    return dict(number_jobs=n,stages=6,calls=n*6,window=32,peak_receipts=peak,unrelated_per_stage=pause,
       min_between=minimum,wrong_actions=bad,duplicate_skips=duplicates,last_accuracy=float(np.mean(success)),
       plans=[dict(mask4=plan[0][-1],mask5=plan[3]) for plan in versions])

if __name__=='__main__':
    out=[run(0),run(16384)]
    assert out[0]['last_accuracy']==out[1]['last_accuracy']
    print(out)
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')