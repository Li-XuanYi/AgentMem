"""Two generations of structure learning, independent workflows, fully synthetic.
Indices are 0-based. A bit mask s selects the ports whose feedback is reused.
"""
from pathlib import Path
from itertools import product
import json
import numpy as np
from graphs import restrictions,solve,ext,witnesses,unpack,design,multiply

ROOT=[1,1,4]
C4=[7,11,13,14]   # all 3-of-4 subsets
C5=[20,21]         # two approved successors, both require read 4
N=4096
W=240
SEED=1115

def pm(rng,shape):
    return rng.integers(0,2,size=shape,dtype=np.int8)*2-1

def engine(rng,n,k,sign,alt):
    # Latent table created before any action is chosen.
    b=np.zeros((6,n),dtype=np.int8)
    g=pm(rng,(6,n))
    # Mixture: .1 useful old ports, .2 graph 11, .25 graph 14,
    # .45 indistinguishable pair with a hidden orientation.
    mass=rng.random(n)
    old=mass<.1
    g[:4,old]=1
    for lo,hi,s in ((.1,.30,11),(.3,.55,14)):
        select=(mass>=lo)&(mass<hi)
        g[4,select]=multiply(g[:4,select],s)
    # For the alternative target mix, the fourth task can prefer graph 11.
    if alt:
        right=(mass>=.30)&(mass<.35)
        g[4,right]=multiply(g[:4,right],11)
        # Switch .05 of the mass from 14 to 11.
    choice=rng.integers(0,4,n)
    for i,T in enumerate((0,2,12,14)):
        ix=np.flatnonzero((mass>=.55)&(choice==i))
        q=k
        for j,mask in enumerate(ROOT+[14]):
            if (T>>j)&1:q^=mask
        assert (q&(T<<1))==(T<<1)
        g[5,ix]=sign*(1 if i in (0,3) else -1)*multiply(g[:5,ix],q)
        for j in range(4):
            if (T>>j)&1:
                b[j+1,ix]=g[j+1,ix]
                g[j+1,ix]=0
    return b,g

def sample(rng,R,law,world,n,final=None):
    x,p=law
    k,sign,alt=world
    b,g=engine(rng,n,k,sign,alt)
    index=rng.choice(len(p),size=n,p=p)
    U=x[:,index]
    D=np.zeros_like(g);Y=D.copy()
    for t in range(len(R)+2):
        if t==0 or (t==len(R)+1 and final is None):
            a=pm(rng,n)
        elif t<=len(R):
            a=U[t-1]*multiply(D,R[t-1])
        else:
            s,w=final
            u=np.where(rng.random(n)<.5*(1+w[index]),1,-1)
            a=u*multiply(D,s)
        Y[t]=b[t]+a*g[t]
        D[t]=Y[t]*a
    return index,D,Y

def analyze(R,law,C):
    x,p=law
    assert abs(sum(p)-1)<1e-8
    assert all(abs(multiply(x,f)@p)<1e-8 for f in restrictions(R))
    out={}
    for s in C:
        F=ext(R,s)
        a,w=witnesses(x,p,F)
        if a<1e-7:
            out[s]=(0,np.zeros(len(p)),np.zeros(len(p)))
            continue
        M=np.array([multiply(x,m) for m in sorted(F)]).T if F else np.empty((len(p),0))
        r=1-M@np.linalg.lstsq(M*np.sqrt(p[:,None]),np.sqrt(p),rcond=None)[0]
        est=r/np.dot(r*r,p)
        assert abs(est@p-1)<1e-7 and np.allclose(M.T@(est*p),0,atol=1e-7)
        assert abs(w@p-a)<1e-7 and np.allclose(M.T@(w*p),0,atol=1e-7)
        out[s]=(a,w,est)
    return out

def facts():
    f=restrictions([1,2,2,14])
    full=solve(4,f)[0];simple=solve(4,{m for m in f if m.bit_count()==2})[0]
    assert abs(full-.4)<1e-8 and abs(simple-.5)<1e-8
    choices=list(range(1,16))
    a,x,p=design(ROOT,choices,[.5]*3)
    schemes={'future_aware':(x,p),'old_only':unpack({'--+':'1/4','++-':'1/4','+++':'1/2'}),
        'maximum_entropy':unpack({'--+':'1/16','-+-':'1/16','-++':'2/16','+-+':'3/16','++-':'3/16','+++':'6/16'})}
    case={}
    for name,law in schemes.items():
        x,p=law
        assert np.allclose(x@p,.5)
        stats=analyze(ROOT,law,choices)
        case[name]=dict(min_strength=min(v[0] for v in stats.values()),total_variation=float(p[(x[0]<0)&(x[2]<0)].sum()),
                        target_strength=stats[10][0],measurable=sum(v[0]>0 for v in stats.values()))
    curve={}
    for eps in [0,.001,.01,.05,.1,.25,.5]:
        vals=[]
        for s in [14,11]:
            strength,x,p=design(ROOT+[s],C5,[.5]*3+[.5-eps])
            assert np.allclose(x@p,[.5]*3+[.5-eps])
            assert abs(strength-(eps if s==14 else .5))<1e-8
            assert min(v[0] for v in analyze(ROOT+[s],(x,p),C5).values())>=strength-1e-8
            vals.append(strength)
        curve[str(eps)]=vals
    # All 32 patterns verify a dual exposing alpha4+alpha5 <= 1/2.
    for _,i,j,k,l in product([-1,1],repeat=5):
        assert (1-i)*(2-j-k-l+j*k*l)>=0
    return dict(full=full,pairs_only=simple,different_laws=case,curve_14_then_11=curve)

def estimate(q,log):
    index,D,Y=log
    t=max(max(s.bit_length() for s in q),1)
    return {s:float(np.mean(est[index]*multiply(D,s)*D[t])) for s,(_,_,est) in q.items()}

def pilot():
    rng=np.random.default_rng(SEED)
    _,x,p=design(ROOT,list(range(1,16)),[.5]*3)
    q4=analyze(ROOT,(x,p),C4)
    plans={}
    for s in C4:
        for level in [.5,.45,.25,0]:
            a,u,pi=design(ROOT+[s],C5,[.5]*3+[level])
            q5=analyze(ROOT+[s],(u,pi),C5)
            plans[s,level]=(a,(u,pi),q5)
    obs={}
    def record(m,k,v):
        obs.setdefault(m,{}).setdefault(k,[]).append(float(v))
    for w in range(W):
        k=C5[w%2];sign=1 if w%4<2 else -1;alt=(w//4)%2==0
        world=(k,sign,alt)
        est=estimate(q4,sample(rng,ROOT,(x,p),world,N))
        greedy=max(C4,key=est.get)
        robust=max((s for s in C4 if plans[s,.5][0]>.49),key=est.get)
        for mode,s,level in [('greedy',greedy,.5),('greedy_slack_05',greedy,.45),
                              ('greedy_slack_25',greedy,.25),('explore',greedy,0),
                              ('reserve',robust,.5)]:
            cap,law,q=plans[s,level]
            z=estimate(q,sample(rng,ROOT+[s],law,world,N))
            pick=max(C5,key=lambda t:abs(z[t]))
            h=1 if z[pick]>0 else -1
            # Independent confirmation then deployment on fresh workflows.
            val=estimate(q,sample(rng,ROOT+[s],law,world,N))
            ok=(cap>1e-7 and h*val[pick]>.04)
            final=(pick,h*q[pick][1]) if ok else None
            _,_,Y=sample(rng,ROOT+[s],law,world,N,final)
            record(mode,'graph_11',s==11)
            record(mode,'accepted',ok)
            record(mode,'right_mask_and_sign',ok and pick==k and h==sign)
            record(mode,'wrong_accepted',ok and (pick!=k or h!=sign))
            record(mode,'old_signed',np.mean(Y[1:4]))
            record(mode,'fourth_signed',np.mean(Y[4]))
            record(mode,'fifth_signed',np.mean(Y[5]))
            record(mode,'sum_signed',np.mean(Y[4]+Y[5]))
    out={m:{k:dict(mean=float(np.mean(a)),sem=float(np.std(a,ddof=1)/np.sqrt(len(a)))) for k,a in metrics.items()} for m,metrics in obs.items()}
    paired={}
    for m in obs:
        diff=np.subtract(obs['reserve']['sum_signed'],obs[m]['sum_signed'])
        paired[m]=[float(np.mean(diff)),float(np.std(diff,ddof=1)/np.sqrt(W))]
    return dict(worlds=W,seed=SEED,n_per_phase=N,stats=out,reserve_minus_each_sum_sem=paired)

if __name__=='__main__':
    data=dict(exact_examples=facts(),two_generations=pilot())
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    print(data['exact_examples'])
    for name,v in data['two_generations']['stats'].items():
        print(name,{k:round(a['mean'],5) for k,a in v.items()})
    print(data['two_generations']['reserve_minus_each_sum_sem'])