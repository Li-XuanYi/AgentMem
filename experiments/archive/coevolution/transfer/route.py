"""Paired audit of what is gained by switching before versus after training.
Deployment is recompiled for the same inferred candidate on both arms.
"""
from pathlib import Path
import json
import numpy as np
from switch import ROOT,OPTIONS,MENU,batch,compare,build,analyze,design,N

def run(worlds=400):
    def generator(i,j):return np.random.default_rng([8751,i,j])
    _,x,p=design(ROOT,list(range(1,16)),[.5]*3)
    estimates=analyze(ROOT,(x,p),list(range(1,16)))
    estimates[0]=(1,None,np.ones(len(p)))
    boot=(ROOT,x,p,{k:estimates[k-16] for k in OPTIONS})
    data={'early':[],'mix_then_choose':[]}
    def optimal(k):
        return max(MENU,key=lambda s:build(s,k)[0])
    for i in range(worlds):
        draw=generator(i,0)
        def task():
            return ((20 if i%2==0 else 30)+int(draw.integers(2)),int(2*draw.integers(2)-1))
        prior,current=task(),task()
        z,_=batch(generator(i,1),prior,boot)
        best=max(OPTIONS,key=lambda j:abs(z[j]))
        for label,menu in [('early',[optimal(best)]),('mix_then_choose',MENU)]:
            plans=[build(m,best)[1] for m in menu]
            train,_=compare(generator(i,2),current,plans)
            pick=max(OPTIONS,key=lambda j:abs(train[j]))
            h=1 if train[pick]>0 else -1
            val,_=compare(generator(i,3),current,plans)
            ok=h*val[pick]>.04
            # Same final router, simulator and draws. Never receives the true mask.
            final=[build(optimal(pick),pick)[1]]
            _,Y=compare(generator(i,4),current,final,(pick,h) if ok else None)
            data[label].append([ok and (pick,h)==current,ok and (pick,h)!=current,Y[4].mean(),Y[5].mean()])
    data={k:np.array(v,dtype=float) for k,v in data.items()}
    data['paired_early_minus_mix']=data['early']-data['mix_then_choose']
    def summary(z):
        mu=z.mean();se=z.std(ddof=1)/np.sqrt(worlds)
        return dict(mean=mu,sem=se,normal_95=[mu-1.96*se,mu+1.96*se])
    return dict(worlds=worlds,seed=8751,phase_size=N,results={k:{s:summary(z) for s,z in zip(
        ['correct','false_accept','four_signed','five_signed'],m.T)} for k,m in data.items()})

if __name__=='__main__':
    out=run()
    print(out)
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')