"""Tool replay: decide if a cached UTC offset still applies on a future date.
Benchmark authority is Python zoneinfo. No external calls, no LLM.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.linalg import hadamard
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, available_timezones, reset_tzpath
import tzdata,json
from pathlib import Path

# Use the installed tzdata release on every operating system.
reset_tzpath(())
N=64
H=hadamard(N)
Z=sorted(k for k in available_timezones() if k.count('/')>=1 and k.split('/')[0] in
    ('Africa','America','Antarctica','Arctic','Asia','Atlantic','Australia','Europe','Indian','Pacific'))
T=24
def truth(year):
    # Two source months (January and July), offsets carried forward 1..12 months.
    stamps=[datetime(year+m//12,1+m%12,15,12,tzinfo=timezone.utc) for m in range(19)]
    table=np.array([[d.astimezone(ZoneInfo(k)).utcoffset().total_seconds() for d in stamps] for k in Z])
    return np.hstack([np.where(table[:,m+1:m+13]==table[:,m:m+1],1,-1) for m in (0,6)])

def fit(estimate,old):
    # A class is represented by a pair of response profiles. No region or time rule.
    bit=np.zeros(N,int)
    for c in np.unique(old):
        ids=np.flatnonzero(old==c)
        if len(ids)<2:continue
        a=estimate[ids]
        u,sv,v=np.linalg.svd(a-a.mean(0),full_matrices=False)
        bit[ids]=(u[:,0]>0).astype(int)
    new=2*old+bit
    policy=np.zeros((4,T),int)
    for c in np.unique(new):
        policy[c]=np.where(estimate[new==c].mean(0)>=0,1,-1)
    return new,policy

def record(rng,Y,old,gen,rep):
    # The public version comes from an immutable launch ordinal before x is drawn.
    k=np.tile(np.arange(N),T*rep)
    t=np.repeat(np.arange(T),N*rep)
    ix=np.arange(len(k))
    sign=1-2*((ix//N)%2)
    x=rng.integers(N,size=len(k))
    a=rng.choice([-1,1],size=len(k))  # internal fair orientation
    b=sign*H[k,x]
    c=old[x]*2-1
    l=rng.choice([-1,1],size=len(k))
    s=np.array([a,a*b,l]) if gen==1 else np.array([a,a*c,a*b])
    # Legal randomized exploration. Recompute is always correct but has utility .5.
    # If reuse is chosen, the verifier returns correctness. Its signed score is +/-1.
    chose=rng.integers(0,2,len(k))
    y=chose*Y[x,t]
    raw=np.bincount(x*T+t,weights=y,minlength=N*T).reshape(N,T)*2/rep
    # Simulated delayed asynchronous returns. No record of x goes to restricted fit.
    delay=rng.integers(16384,65537,len(k))
    order=np.argsort(ix+delay)
    del x
    return (ix[order],s[:,order],t[order],y[order]),raw

def recover(report,gen,rep):
    ix,s,t,y=report
    k=ix%N
    sign=1-2*((ix//N)%2)
    channel=s[0]*s[gen]
    response=np.bincount(k*T+t,weights=sign*channel*y,minlength=N*T).reshape(N,T)
    return H.T@response*(2/rep)

def utility(Y,state,rule):
    # Verifier replay for all zone/date pairs. Fresh jobs only, later years.
    a=rule[state]
    return float(np.mean(np.where(a==1,(1+Y)/2,.5)))

def compile_read(state):
    # Simulate two published concepts. A sign suffices for the old query randomness.
    for orient in [-1,1]:
        s1=np.full(N,orient)
        s2=orient*(2*(state//2)-1)
        s3=orient*(2*(state%2)-1)
        assert np.array_equal(2*(s1*s2==1)+(s1*s3==1),state)

def test(rng,ys,rep,raw_mode):
    old=np.zeros(N,int)
    # Current constant feature with independently fitted suffix profile.
    rule=np.ones((4,T),int)
    out={}
    for g,(train,confirm) in enumerate([(0,1),(2,3)],1):
        data,raw=record(rng,ys[train],old,g,rep)
        est=raw if raw_mode else recover(data,g,rep)
        baseline=old.copy()
        previous=rule.copy()
        # Refit suffix-only control with the SAME reports and no new memory.
        for c in np.unique(old):previous[c]=np.where(est[old==c].mean(0)>=0,1,-1)
        new,p=fit(est,old)
        # Confirmation uses new year, one pass per zone/date, only differences returned.
        # The two controllers can be run without retaining x; verifier compares paired outcomes.
        delta=utility(ys[confirm],new,p)-utility(ys[confirm],old,previous)
        admit=delta>.002
        if admit:old,rule=new,p
        else:
            old=2*old
            rule=np.zeros((4,T),int);rule[::2]=previous[:2]
        if g==2:
            compile_read(old)
            out['frozen_refit']=utility(ys[4],baseline,previous)
        out['stage'+str(g)]=utility(ys[4],old,rule)
        out['admit'+str(g)]=float(admit)
        out['classes'+str(g)]=len(np.unique(old))
        if g==1:out['no_concept']=utility(ys[4],baseline,previous)
    out['always_reuse']=utility(ys[4],np.zeros(N,int),np.ones((1,T)))
    out['oracle']=float(np.mean(np.where(ys[4]==1,1,.5)))
    return out,old,rule

def run():
    years=[2014,2016,2018,2020,2023]
    db=np.array([truth(y) for y in years])
    result=dict(years=years,source=tzdata.__version__,n_regions=len(Z),worlds=48,n=N,t=T,results={})
    for rep in [16,64,256]:
        rows=[]
        for w in range(48):
            ids=np.random.default_rng([781,w]).choice(len(Z),size=N,replace=False)
            ys=db[:,ids]
            seed=[135,w,rep]
            d,state,p=test(np.random.default_rng(seed),ys,rep,False)
            raw,_,_=test(np.random.default_rng(seed),ys,rep,True)
            d['raw']=raw['stage2'];d['delta']=d['stage2']-d['frozen_refit']
            rows.append(d)
            if w==0 and rep==256:
                result['example']={'zones':[Z[i] for i in ids],'classes':state.tolist(),'policy':p.tolist()}
        agg={k:[float(np.mean(v)),float(np.std(v,ddof=1)/np.sqrt(len(v)))] for k in rows[0] for v in [[d[k] for d in rows]]}
        result['results'][rep]=dict(mean_se=agg,rows=rows)
        print(rep,{k:round(v[0],5) for k,v in agg.items()},agg['delta'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':run()
