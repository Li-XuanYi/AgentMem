"""Change the credit program after concept birth. No raw x or trial bit stored.
Grouped multinomials exactly integrate the old query and the archived state.
"""
from pathlib import Path
import runpy,json
import numpy as np
prior=runpy.run_path(str(Path(__file__).with_name('endogenous-cube.py')))
design=prior['compile_modes'](3,.375)
p=np.array(design['frequencies'])*np.array([.375,.125])
r=np.array(design['gain'])
v=np.array([-1/30,-1.])
truth=r@(p*v)
V=design['risk']
eps=.01
assert np.isclose(truth,.26875)
def draw(rng,repeats,match_rate,correlation):
    # Each decision uses one of the two public orientations. Recover only
    # the signed counts on previously impossible codes. All other codes pool.
    # Vectorized exact multinomial by sequential conditional binomials.
    x=np.asarray(correlation)
    rates=np.concatenate([(1+x[...,None]*v)*p*.5*match_rate,(1-x[...,None]*v)*p*.5*match_rate],axis=-1)
    left=np.ones_like(x,dtype=np.int64)*repeats
    mass=np.ones_like(x,dtype=float);est=np.zeros_like(mass)
    for i in range(4):
        hits=rng.binomial(left,rates[...,i]/mass)
        est+=hits*r[i%2]*(1 if i<2 else -1)
        left-=hits
        mass-=rates[...,i]
    return est
def run():
    store={}
    for k in (4,8,16,32,64):
        trials=4000
        rng=np.random.default_rng([409,k])
        f=np.where(np.argsort(rng.random((trials,k)))<k//2,1,-1)
        # An initial k-way logging program; sign-group membership is hidden.
        discovery=int(128*k/eps)
        learned=draw(rng,discovery,eps/k,f)
        concept=np.where(np.argsort(np.argsort(learned,axis=1),axis=1)>=k//2,1,-1)
        assert np.all(concept.sum(1)==0)
        fields={'initial_total':discovery*k,'agreement':np.mean(concept==f),'tests':{}}
        for name in ['reuse','partial','unrelated','no_signal']:
            if name=='unrelated':other=np.where(np.argsort(rng.random((trials,k)))<k//2,1,-1)
            elif name=='no_signal':other=np.zeros_like(f)
            elif name=='partial':other=f*rng.choice([-1,1],size=f.shape,p=[.25,.75])
            else:other=f.copy()
            # New task orientation, independent across worlds.
            other*=rng.choice([-1,1],size=(trials,1))
            expected=truth*np.mean(concept*other,axis=1)
            n=25600
            # Frozen code runs a singleton test. New code groups by learned class.
            frozen=draw(rng,n//k,eps/k,other)
            a=(frozen*concept).sum(1)*k/(n*eps)
            groups=np.stack([np.sum(other*(concept==s),1)*2/k for s in [-1,1]],axis=1)
            pooled=draw(rng,n//2,eps/2,groups)
            b=(pooled[:,1]-pooled[:,0])*2/(n*eps)
            result={}
            for label,z in [('frozen',a),('compiled',b)]:
                effect=(np.where(z>0,1,np.where(z<0,-1,0))*expected)/2
                result[label]=dict(mse=np.mean((z-expected)**2),bias=np.mean(z-expected),
                    gain=effect.mean(),gain_se=effect.std(ddof=1)/np.sqrt(trials),
                    scaled=np.mean((z-expected)**2)*n*eps)
            result['ratio']=result['frozen']['mse']/result['compiled']['mse']
            result['paired_gain']=(np.sign(b)-np.sign(a))@expected/2/trials
            result['paired_se']=np.std((np.sign(b)-np.sign(a))*expected/2,ddof=1)/np.sqrt(trials)
            result['role_limit']=np.mean(abs(expected))/2
            fields['tests'][name]=result
        store[k]=fields
        test=fields['tests']['reuse']
        print(k,round(fields['agreement'],3),round(test['ratio'],3),test['frozen']['gain'],test['compiled']['gain'],test['paired_se'])
    return dict(eps=eps,trials=trials,n_per_new_task=n,risk=V,truth=truth,results=store)
if __name__=='__main__':
    data=run()
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
