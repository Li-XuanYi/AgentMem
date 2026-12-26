"""One shared anonymous language, no hidden vocabulary given to the learner.
All charts and catalogues are data-free; private state is one of <=6 labels.
"""
import numpy as np
from pathlib import Path
import math,random,runpy,json
from collections import Counter
model=runpy.run_path(str(Path(__file__).with_name('transport-moment.py')))
env=model['env']
def compile_menu(tables,cats,n):
    menu=[]
    for a,(q,c) in enumerate(zip(tables,cats)):
        # Representative roots of each subgroup choose the memory to start.
        # To settle in state z, map the intervention to root zero using a
        # precompiled program permutation. No trajectory readback.
        Q=c['A']
        for s in range(len(Q[0])):
            for t in np.flatnonzero(c['lens']<=2):
                O=c['orb'][t]
                if not 0<len(O):continue
                num=c['C'][c['maps'][:,s],t]
                if not max(num):continue
                menu.append(dict(id=len(menu),machine=a,s=s,t=int(t),r=int(c['lens'][t]),
                  size=len(O),p=num.astype('float64')/len(O)))
    return menu

def materialize(m,G,Qs,cats):
    a,s,t=m['machine'],m['s'],m['t']
    q=Qs[a];c=cats[a]
    A=c['A'];ss=[]
    for z in range(len(A[0])):
        gidx=next(i for i,w in enumerate(q['z']) if w[0]==z)
        b=[]
        for x in c['orb'][t]:
            b.append(tuple(G[gidx][j] for j in range(len(G[0])) if x>>j&1))
        ss.append(b)
    return A,s,ss

def physical_run(ctrl,T,f,rng,L):
    # Drawing an input path, not querying the calibration sandbox.
    A,z,subs=ctrl
    mask=f
    for x in rng.randbytes(L//4):
        for _ in range(4):
            a=x&3;x>>=2
            if a>=2:continue  # public idle tick, both programs hold state
            z=A[a][z]               # only retained agent state
            mask=T[a][mask]          # simulator-private current success table
    probe=rng.choice(subs[z])
    return int(all(mask>>i&1 for i in probe))

def entropy(x):
    if x<=0 or x>=1:return 0.
    return -x*math.log2(x)-(1-x)*math.log2(1-x)

def select(C,menu,weights):
    best=(-1.,None)
    for m in menu:
        p=m['p'][C]
        gain=entropy(sum(w*x for w,x in zip(weights,p)))-sum(w*entropy(x) for w,x in zip(weights,p))
        if gain>best[0]+1.e-12:best=(gain,m)
    return best

def loglike(p,h,N):
    # Exact-zero likelihood where an observed response is impossible.
    with np.errstate(divide='ignore'):
        return (np.log(p)*h if h else 0.)+(np.log1p(-p)*(N-h) if N>h else 0.)

def choose(C,V,rnd):
    # Pick a single source-side program for a fresh workflow.
    u=rnd.choice(C.tolist())
    best=max(int(sum((int(f)>>i)&1 for f in C)) for i in range(15))
    choose=[i for i in range(15) if sum((int(f)>>i)&1 for f in C)==best]
    i=rnd.choice(choose)
    return int(u==V),int(V>>i&1)

def main():
    tool,key=env['make_tool'](random.Random(61131))
    W,T,calls=env['language'](lambda w:tool(0,w),range(2))
    G,Qs=model['machines'](T,6);n=len(W)
    cats=[model['catalog'](G,q,n) for q in Qs]
    menu=compile_menu(Qs,cats,n)
    controllers=[materialize(m,G,Qs,cats) for m in menu]
    # The only optimizer in stage one is maximal single-probe separation.
    old=max(range(len(Qs)),key=lambda j:len(set(cats[j]['codes'][0])))
    first=[m for m in menu if m['machine']==old and m['r']==1]
    # Generator: select every ambiguous two-success table under the former
    # operator. Neither the support size nor the class is given to the fit.
    blind=cats[old]['codes'][-1];cnt=np.bincount(blind)
    trials=[f for f in range(1<<n) if f.bit_count()==2 and cnt[blind[f]]>1]
    assert len(trials)==45
    # Build all prices from the menus, no privileged orbital queries.
    T=[model['mask_action'](p).tolist() for p in T]
    L=512;R=40;K=120;rnd=random.Random(44711);rows=[]
    pair_menu=[m for m in menu if m['r']==2]
    for truth in trials:
        rnd=random.Random(44711+truth)
        ll=np.zeros(1<<n)
        for m in first:
            hits=sum(physical_run(controllers[m['id']],T,truth,rnd,L) for _ in range(R))
            ll+=loglike(m['p'],hits,R)
        C=np.flatnonzero(ll>=max(ll)-1.e-8)
        frozen=choose(C,truth,rnd)
        gaps=[];updates=[];solutions={}
        for protocol in ['optim','random','fixed','unweighted','balanced','one']:
            rnd=random.Random(22555+truth)
            Z=C.copy()
            scores=np.zeros(len(C))
            chosen=[]
            schedule=[]
            if protocol=='balanced':
                cand={}
                for y in pair_menu:
                    p=y['p'][C];v=entropy(np.mean(p))-np.mean([entropy(x) for x in p])
                    cand.setdefault(tuple(p),(v,y))
                opt=max(v for v,m in cand.values())
                schedule=[m for v,m in cand.values() if abs(v-opt)<1.e-12]
            for t in range(0,K,10):
                if len(Z)==1:
                    solutions.setdefault(protocol,{})[t+10]=[len(Z),*choose(Z,truth,rnd)]
                    continue
                # Discovery is driven by remaining disagreeing responses.
                if protocol=='random':m=rnd.choice(pair_menu)
                elif protocol=='balanced':m=schedule[t//10%len(schedule)]
                else:
                    eligible=([p for p in menu if p['machine']==old] if protocol=='fixed' else [p for p in menu if p['r']==1] if protocol=='one' else menu)
                    weights=np.exp(scores[np.isfinite(scores)]-max(scores)) if protocol=='optim' else np.ones(len(Z))
                    gain,m=select(Z,eligible,weights/weights.sum())
                    if protocol=='optim':gaps.append(float(gain))
                    if gain<1.e-14:
                        solutions.setdefault(protocol,{})[t+10]=[len(Z),*choose(Z,truth,rnd)]
                        continue
                hits=sum(physical_run(controllers[m['id']],T,truth,rnd,L) for _ in range(10))
                chosen.append((m['machine'],m['r'],m['id'],int(hits)))
                scores+=loglike(m['p'][C],hits,10)
                # Only eliminate candidates with a logical contradiction.
                Z=C[np.isfinite(scores)]
                if not len(Z):Z=C.copy();scores=np.zeros(len(C))
                J=C[scores>=max(scores)-1.e-9]
                solutions.setdefault(protocol,{})[t+10]=[len(Z),*choose(J,truth,rnd)]
            updates.append(chosen)
        rows.append(dict(truth=truth,retained=list(map(int,C)),contains=bool(truth in C),frozen=frozen,
                    operators=updates,evidence=gaps,results=solutions))
    summary={key:sum(r[key] for r in rows) for key in ['contains']}
    summary.update(dict(pilot_actions=len(first)*R,horizon=L,classes=len(trials),
         first_size=dict(Counter(len(r['retained']) for r in rows)),
         frozen_exact=sum(r['frozen'][0] for r in rows),frozen_hit=sum(r['frozen'][1] for r in rows)))
    for name,z in enumerate(['optim','random','fixed','unweighted','balanced','one']):
        summary[z]={}
        for s in [20,40,80,120]:
            sol=[r['results'][z][s] for r in rows]
            summary[z][s]=[sum(a==1 for a,b,c in sol),sum(b for a,b,c in sol),sum(c for a,b,c in sol)]
        a=[t for r in rows for t in r['operators'][name]]
        summary[z]['actions']=sum(q[1]*10 for q in a)
        summary[z]['probes']=dict(Counter(str(q[:2]) for q in a))
    out=dict(summary=summary,old=old,calibration_calls=calls,models=len(cats),queries=len(menu),runs=rows)
    print(summary,flush=True)
    return out
if __name__=='__main__':
    Path(__file__).with_suffix('.json').write_text(json.dumps(main(),indent=1)+'\n',encoding='utf8')
