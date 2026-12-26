"""Stress test of post-selection and unresolved payoffs in two observationally identical worlds."""
import runpy,json
from pathlib import Path
import numpy as np
m=runpy.run_path(str(Path(__file__).with_name('pool-cancel.py')))
P=m['P'];solve=m['solve'];scores=m['scores'];value=m['evaluate'];target=m['target']
def one(seed,N):
    r=np.random.default_rng(seed);W=m['W']
    # Disjoint from the training seed range. Truth is a random deployable template
    # with each local direction drawn from the set of 18 that are ambiguous alone.
    pool=[j for j in range(26) if j not in m['local']]
    rule=r.choice(pool,9)*3+r.integers(3,size=9)
    g=(target(rule)[:,None]==np.arange(3))-.3333333333333333
    v=P['project'](.5+g)-.5
    h=g-v
    plus=v+3*h;minus=v-3*h
    scale=.49/max(abs(plus).max(),abs(minus).max())
    good=.5+scale*plus;bad=.5+scale*minus
    assert abs(P['project'](good)-P['project'](bad)).max()<1e-10
    if N:emp=P['read'](P['logging'](9739+seed,good,N),N)
    else:emp=.5+scale*v
    y=scores(emp)
    A=scores(good);B=scores(bad)
    out={}
    for mode in ('unrestricted','alone','joint'):
        p=solve(y,mode)
        a=value(A,p);b=value(B,p)
        if mode!='unrestricted':assert abs(a-b)<1e-9
        out[mode]=[a,b,(a+b)/2,min(a,b),int(m['violation'](p)>0)]
    # Conditional ceiling with either full truth.
    out['oracle']=[value(s,solve(s,'unrestricted')) for s in [A,B]]
    return dict(seed=seed,n=N,scale=scale,result=out)
if __name__=='__main__':
    data=[];summary=[]
    for N in [0,2430,9720,24300]:
        jobs=[one(i,N) for i in range(3893,3909)]
        data+=jobs
        out={k:np.mean([r['result'][k] for r in jobs],axis=0).tolist() for k in jobs[0]['result']}
        print(N,out,flush=True);summary.append(dict(n=N,stats=out))
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=summary,runs=data),indent=2),
        encoding='utf8')
