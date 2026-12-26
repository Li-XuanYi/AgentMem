"""Finite-sample discovery -> generated executable class -> new experiment.
SQLite states are out of bounds for the learner. Cached environment computes
exact response probabilities and uses multinomially grouped independent jobs.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import runpy,json
from pathlib import Path
from itertools import combinations_with_replacement,product
from collections import deque
import numpy as np
from branch import Machine,holds,width,evalbit
db=runpy.run_path(str(Path(__file__).with_name('branch-sql.py')))
model=runpy.run_path(str(Path(__file__).with_name('endogenous-learn.py')))
draw=model['draw'];truth=model['truth']

def resources():
    # Equiprobable structural calibration over distinct reachable templates.
    example={}
    for t in combinations_with_replacement(range(3),4):example.setdefault(db['graph'](t),t)
    tasks=[]
    for i in range(3):
        for count in (1,2,3):
            y=[]
            for t in example.values():
                db['reset'](t)
                y.append(db['db'].execute('select case when count(*)>=? then 1 else -1 end from t where v=?',(count,i)).fetchone()[0])
            tasks.append(y)
    return list(example),np.array(tasks)

from functools import lru_cache
@lru_cache(None)
def actual_response(src,q):
    return sum(holds(x,q) for x in src)/len(src)
def finite_probe(src,rng,n,rate,threshold=0):
    src=tuple(src)
    stats=[0,0,0];memo={}
    # One fixed public mode j=1, a positive bit is exposed with probability .375.
    # The other mode (j=3) never puts mass on the one-defect codes.
    def detect(q):
        if q not in memo:
            p=actual_response(src,q)
            prob=(1-rate)*p+rate*(1-p)
            hits=rng.binomial(n,.375*prob)
            stats[0]+=n;stats[1]+=1;stats[2]=max(stats[2],width(q))
            memo[q]=hits>threshold
        return memo[q]
    return detect,stats

def infer_graph(ask,limit=40):
    todo=deque([()]);out=[];splits=0
    while todo:
        q=todo.popleft()
        if len(q)>18 or splits>40:return []
        reps=[()];table=[];mixed=False
        for i,source in enumerate(reps):
            if i>=limit:return []
            row=[]
            for b in range(3):
                w=source+(b,)
                for j,r in enumerate(reps):
                    neg=q+((w,r,False),);pos=q+((w,r,True),)
                    same=ask(pos);diff=ask(neg)
                    if not same and not diff:return []
                    if same and diff:
                        todo.extend([neg,pos]);mixed=True;splits+=1;break
                    if same:break
                else:
                    j=len(reps);reps.append(w)
                if mixed:break
                row.append(j)
            if mixed:break
            table.append(tuple(row))
        if not mixed:out.append((q,Machine(tuple(table))))
    return out

def evaluate():
    src,labels=resources()
    trace=[]
    for n in [96,256,512,1024]:
        for noise in [0.,.000001,.0001] if n==512 else [0.]:
            for j in range(12):
                ask,stats=finite_probe(src,np.random.default_rng([9981,n,j]),n,noise)
                seen=infer_graph(ask)
                ok=len(seen)==len(src) and {m for _,m in seen}==set(src)
                trace.append(dict(n=n,noise=noise,world=j,graphs=len(seen),exact=ok,samples=stats[0],tests=stats[1],max_width=stats[2]))
            print('graph',n,noise,sum(t['exact'] for t in trace[-12:]),trace[-1]['samples'])
    for noise in [.000001,.0001,.001,.003]:
        for j in range(12):
            ask,stats=finite_probe(src,np.random.default_rng([893,j]),1024,noise,threshold=4)
            seen=infer_graph(ask)
            ok=len(seen)==len(src) and {m for _,m in seen}==set(src)
            trace.append(dict(n=1024,threshold=4,noise=noise,world=j,graphs=len(seen),exact=ok,samples=stats[0],tests=stats[1],max_width=stats[2]))
        print('threshold',noise,sum(t['exact'] for t in trace[-12:]))
    # An independently seeded structural calibration. No retries.
    ask,cost=finite_probe(src,np.random.default_rng(1103),512,0.)
    seen=infer_graph(ask);k=len(seen)
    assert k==len(src) and {m for _,m in seen}==set(src)
    # A fresh job executes these learned predicates, not a side-channel ID.
    event=np.array([[holds(x,q) for q,_ in seen] for x in src])
    assert np.all(event.sum(0)==1) and np.all(event.sum(1)==1)
    Y=labels@event
    rng=np.random.default_rng(732)
    rho=.05;worlds=384;N=120000
    out=[]
    for j in range(len(labels)):
        f=np.broadcast_to(Y[j],(worlds,k))
        # Per-cell discovery.
        estimate=draw(rng,48000,rho/k,f)*k/(48000*rho)
        learned=np.where(estimate>=0,1,-1)
        # No label-based rebalancing; new questions can have unequal sizes.
        # Test relative to the best constant estimated on discovery.
        base=np.where(estimate.mean(1)>=0,1,-1)
        signed=draw(rng,48000,rho/k,f)*k/(48000*rho)
        margin=np.mean((learned-base[:,None])*signed,axis=1)
        keep=(margin>.035)&(np.ptp(learned,axis=1)>0)
        concept=np.where(keep[:,None],learned,base[:,None])
        # Unknown next tasks are new SQL thresholds or the same comparison
        # with an independently shuffled direction.
        for follow in range(len(labels)):
            g=rng.choice([-1,1],size=(worlds,1))*Y[follow]
            real=truth*(concept*g).mean(1)
            # For each p, schedule exactly p N group questions and
            # (1-p) N singleton questions on an independent next cohort.
            for prop in [0,.5,.9,1]:
                nA=round(N*(1-prop))//k
                nB=round(N*prop)//2
                unit=draw(rng,nA,rho/k,g)
                individual=np.zeros(worlds) if nA==0 else np.sum(unit*concept,1)/(nA*rho)
                grouped=np.zeros(worlds)
                for s in [-1,1]:
                    sizes=(concept==s).sum(1)
                    means=((concept==s)*g).sum(1)/np.maximum(1,sizes)
                    hits=draw(rng,nB,rho*sizes[:,None,None]/k,means[:,None])[:,0]
                    grouped+=s*hits/(max(nB,1)*rho)
                # Precision weighting; actual labels are unknown.
                a=1-prop; b=prop*k/2
                result=(a*individual+b*grouped)/(a+b)
                adv=.5*np.sign(result)*real
                out.append(dict(train=j,test=follow,p=prop,accept=float(keep.mean()),
                   mse=float(np.mean((real-result)**2)),bias=float(np.mean(real-result)),
                   predicted_scale=float(model['V']*k/(N*rho*(a+b))),
                   conditional_gain=float(adv.mean()),g2=float(np.mean(adv**2)),population_gain=float(adv.mean()*rho)))
    def avg(vals,field):return float(np.mean([v[field] for v in vals]))
    summary={}
    for task,key in [('same',lambda r:r['train']==r['test']),('new',lambda r:r['train']!=r['test'])]:
        summary[task]={}
        for p in [0,.5,.9,1]:
            selected=[z for z in out if key(z) and z['p']==p]
            summary[task][p]={s:avg(selected,s) for s in ('accept','mse','bias','predicted_scale','conditional_gain','population_gain')}
        print(task,summary[task])
    return dict(structure=trace,main_calibration=cost,roles=k,worlds=worlds,per_period=N,
        first_discovery=48000*k,first_confirmation=48000*k,summary=summary,all_tasks=out,
        predicates=[q for q,m in seen])
if __name__=='__main__':
    out=evaluate()
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
