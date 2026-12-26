"""Recover unanticipated delayed contrasts while preserving every old readout.
Eight internal states. Per-episode observations at learning time are program index,
retained state, executed sign and reward. x is erased before reward.
"""
import numpy as np
import json
from pathlib import Path
from itertools import combinations,product
from scipy.optimize import linprog
from scipy.linalg import hadamard

S=np.array(list(product([-1,1],repeat=3)),dtype=int)
# Each row gives the joint law of the independently requested legacy
# coordinate and its returned sign. The eight corners are mandatory.
D=np.stack([((S[:,i]==a)/3.) for i in range(3) for a in (-1,1)],axis=1)
RATE=np.ones(6)/6
N=32
PROBES=hadamard(N).astype(int)
WORLD=200
SEED=3027

def bit_tests(I):
    # Automatic enumeration of post-commitment readers with equal counts.
    for subset in combinations(I[1:],len(I)//2-1):
        out=np.zeros(8,int);out[I]=-1;out[[I[0],*subset]]=1
        if np.all(out@S==0):yield out

def fiber(I):
    n=len(I);low=[];high=[]
    for d in np.eye(n):
        for sign,values in ((1,low),(-1,high)):
            lp=linprog(d*sign,A_eq=D[I].T,b_eq=RATE,method='highs')
            assert lp.success
            values.append(float(lp.fun*sign))
    return [i for i,a,b in zip(I,low,high) if b>1e-8 and b-a<1e-8]

def layouts():
    # All entries use exactly four states per new bit, uniform on its fiber.
    out=[]
    for head in bit_tests(np.arange(8)):
        read=np.zeros(8,int);fixed=[];choices=[]
        for c in (-1,1):
            I=np.flatnonzero(head==c)
            fixed+=fiber(I)
            laws=list(bit_tests(I));choices.append(len(laws))
            if laws:read+=laws[0]
        out.append(dict(head=head,read=read,fixed=fixed,choices=choices))
    return sorted(out,key=lambda row:len(row['fixed']))

def experiment(rng,f,head,read,old,rep,raw=False):
    # One scheduled question per episode, shared independently of this history.
    # Current x is available only during encoding, never to late credit().
    k=np.repeat(np.arange(N),rep)
    x=rng.integers(N,size=len(k))
    ctx=old[x]
    assert rep%2==0
    b=1-2*(np.arange(len(k))%2)
    a=PROBES[k,x]*b
    slots=np.empty(len(k),dtype=int)
    if raw:
        slots[:]=x
        return k,slots,np.where(rng.random(len(x))<.5,1,-1),x
    for c in np.unique(ctx):
        for v in (-1,1):
            eligible=(head==c) if head is not None else np.ones(8,bool)
            if read is not None:eligible&=(read==v)
            ix=np.flatnonzero((a==v)&(ctx==c))
            ids=np.flatnonzero(eligible)
            if not len(ids):raise AssertionError('illegal channel')
            assert np.allclose(D[ids].mean(axis=0),RATE)
            slots[ix]=rng.choice(ids,size=len(ix))
    old_action=S[slots,rng.integers(3,size=len(k))]
    return k,slots,old_action,x

def collect(rng,f,head,read,old,rep,raw=False):
    k,s,a,x=experiment(rng,f,head,read,old,rep,raw)
    # Verifier sees the case. Project task stream is independent across episodes.
    y=np.where(2*rng.random(len(x))<1+.15+a*(.54*f[x]+.12*old[x]),1,-1)
    return k,s,a*y

def credit(record,read,raw=False):
    k,s,response=record
    if raw:
        return np.bincount(s,weights=response,minlength=N)/np.maximum(1,np.bincount(s,minlength=N))
    v=np.zeros(len(s)) if read is None else read[s]
    # This linear inverse is the synthesized receipt operator for each requested split.
    return PROBES.T@(np.bincount(k,weights=response*v*(1-2*(np.arange(len(k))%2)),minlength=N)/(len(k)//N))

def generate(rng,old):
    f=np.empty(N,int)
    for v in np.unique(old):
        idx=np.flatnonzero(old==v)
        f[idx]=rng.permutation(np.tile([-1,1],len(idx)//2))
    return f

def learn(rng,f,old,head,read,rep,raw=False,stale=False):
    # Score, split histories on recovered credit, independently confirm.
    provision=collect(rng,f,head,read,old,rep,raw)
    dec=head if stale else read
    est=credit(provision,dec,raw)
    new=np.empty(N,int)
    for v in np.unique(old):
        ids=np.flatnonzero(old==v)
        order=ids[np.argsort(est[ids],kind='stable')]
        new[order]=1;new[order[:len(order)//2]]=-1
    confirm=credit(collect(rng,f,head,read,old,rep,raw),dec,raw)
    passed=float(new@confirm/N)>.18
    return new,passed

def run():
    configs=layouts()
    good=configs[0];bad=configs[-1]
    assert len(configs)==4 and len(bad['fixed'])==8
    assert sum(not c['fixed'] for c in configs)==3
    # Candidate generation for stage one uses an independent direction.
    initial=configs[1]['head']
    assert np.allclose(initial@S,0)
    rounds=[24,96,384,1024]
    summary={}
    for rep in rounds:
        obs={}
        for it in range(WORLD):
            rng=np.random.default_rng([SEED,it,rep])
            empty=np.zeros(N,int)
            f=generate(rng,empty)
            next_f=generate(rng,f)
            old,ok=learn(rng,f,empty,None,initial,rep)
            obs.setdefault('first',[]).append([ok,ok*np.mean(old*f),np.mean(old==f)])
            random_conf=configs[rng.integers(len(configs))]
            for name,c in [('adapt',good),('fixed_tetrahedron',bad),('random_layout',random_conf),
               ('max_entropy',good),('stale',good),('raw_plus',good),('matched_code',good)]:
                read=c['read'] if not c['fixed'] and name!='max_entropy' else None
                local=np.random.default_rng([SEED+1,it,rep])
                prediction,approved=learn(local,next_f,old,c['head'],read,rep,raw=name=='raw_plus',stale=name=='stale')
                accepted=bool(approved and ok)
                # Study value on a new role with fair action when no split is accepted.
                series=np.random.default_rng([SEED+2,it,rep])
                i=series.integers(N,size=4096)
                action=prediction[i] if accepted else series.choice([-1,1],size=len(i))
                test=np.mean(2*series.random(len(i))<1+.54*action*next_f[i])
                obs.setdefault(name,[]).append([accepted,accepted*np.mean(next_f*prediction),np.mean(next_f==prediction),test])
        summary[rep]={k:dict(accept=np.mean(v,axis=0)[0],gain=np.mean(v,axis=0)[1]*.54/2,
             gain_se=np.std(v,axis=0,ddof=1)[1]*.54/(2*np.sqrt(WORLD)),agreement=np.mean(v,axis=0)[2],test=np.mean(v,axis=0)[3] if len(v[0])>3 else None) for k,v in obs.items()}
    return dict(seed=SEED,worlds=WORLD,n=N,tables=[{k:v.tolist() if hasattr(v,'tolist') else list(map(int,v)) for k,v in d.items()} for d in configs],
        results=summary)

if __name__=='__main__':
    out=run()
    print(out['tables'])
    for n,z in out['results'].items():print(n,{k:[round(v['accept'],3),round(v['gain'],4)] for k,v in z.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
