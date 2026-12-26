"""Full-likelihood follow-up. No zeroing candidates with small positive mass.
Random masks are sampled over the entire library, not restricted by a pilot.
"""
from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import numpy as np, random, json,runpy,math
env=runpy.run_path(str(Path(__file__).with_name('transport-cycle.py')))
model=env['model']
def H(P):
    with np.errstate(divide='ignore',invalid='ignore'):
        return -(np.where(P>0,P*np.log2(P),0.)+np.where(P<1,(1-P)*np.log2(1-P),0.))
def fit():
    tools,_=env['env']['make_tool'](random.Random(61131))
    W,T,calls=env['env']['language'](lambda w:tools(0,w),range(2))
    n=len(W);G,Qs=model['machines'](T,6)
    cats=[model['catalog'](G,q,n) for q in Qs]
    menu=env['compile_menu'](Qs,cats,n)
    controllers=[env['materialize'](m,G,Qs,cats) for m in menu]
    old=max(range(len(Qs)),key=lambda j:len(set(cats[j]['codes'][0])))
    first=[m['id'] for m in menu if m['machine']==old and m['r']==1]
    T=[model['mask_action'](p).tolist() for p in T]
    b=cats[old]['codes'][-1];cnt=np.bincount(b)
    hard=[f for f in range(1<<n) if f.bit_count()==2 and cnt[b[f]]>1]
    assert len(hard)==45
    broad=random.Random(768112).sample(range(1<<n),128)
    P=np.stack([m['p'] for m in menu]);HP=H(P)
    full=np.arange(1<<n)
    pop=(full[:,None]>>np.arange(n))&1
    out=[]
    for trial,truth in enumerate(hard+broad):
        rng=random.Random(110294+trial)
        ll=np.zeros(len(full))
        def update(lik,m,N,r):
            x=sum(env['physical_run'](controllers[m],T,truth,r,512) for _ in range(N))
            lik+=env['loglike'](P[m],x,N)
        for a in first:update(ll,a,40,rng)
        for policy in ('all','frozen','single','random','stay'):
            v=ll.copy();r=random.Random(5334+trial)
            eligible=np.asarray([m['id'] for m in menu if
               (policy!='frozen' or m['machine']==old) and (policy!='single' or m['r']==1)])
            cost=0;ops=[]
            for j in range(0 if policy=='stay' else 12):
                assert np.isfinite(v[truth])
                if policy=='random':
                    a=int(r.choice(eligible))
                else:
                    # The guard keeps log weights representable in double precision.
                    J=full[v>v.max()-42]  # at most 32768*exp(-42) omitted for scheduling only
                    weight=np.exp(v[J]-v.max());weight/=weight.sum()
                    D=H(P[:,J]@weight)-HP[:,J]@weight
                    a=int(eligible[np.argmax(D[eligible])])
                    if D[a]<1.e-11:break
                update(v,a,10,r)
                cost+=10*menu[a]['r'];ops.append(a)
            idx=np.flatnonzero(v>v.max()-1.e-9)
            w=np.exp(v-v.max());w/=w.sum()
            marginal=w@pop
            hit=np.flatnonzero(marginal>=marginal.max()-1.e-9)
            out.append(dict(group='hard' if trial<len(hard) else 'broad',trial=trial,policy=policy,
                truth=truth,posterior=float(w[truth]),negative_log=float(-v[truth]+v.max()+math.log(np.exp(v-v.max()).sum())),
                map_exact=int(truth in idx)/len(idx),service=np.mean(pop[truth,hit]).item(),
                high_conf_wrong=bool(w.max()>.95 and w[truth]<.95),extra=cost,operators=ops))
        if trial%50==0:print('completed',trial,flush=True)
    summary={}
    for group in ['hard','broad']:
        summary[group]={}
        for policy in ('all','frozen','single','random','stay'):
            X=[r for r in out if r['group']==group and r['policy']==policy]
            summary[group][policy]={k:sum(r[k] for r in X)/len(X) for k in
                  ('map_exact','service','extra','negative_log','high_conf_wrong','posterior')}
    print(summary)
    return dict(summary=summary,initial=480,runs=out)
if __name__=='__main__':
    Path(__file__).with_suffix('.json').write_text(json.dumps(fit(),indent=1)+'\n',encoding='utf8')
