"""Same 144 states. Stronger timing permission throughout the fit, no q1 certificate."""
from pathlib import Path
import json,numpy as np,runpy
a=runpy.run_path(str(Path(__file__).with_name('pool-adapt.py')))
c=a['c'];P=c['P'];X=P['X'];Z=P['Z'];m=c['m']
W=np.array([w for w in m['W'] if w[w!=0][0]==1])
assert len(W)==13
def read(seed,R,n):
    rng=np.random.default_rng(seed)
    a,b,u,z,d=rng.integers(3,size=(5,n));row=rng.integers(13,size=n)
    s=np.zeros((n,6),np.int16);s[:,2:5]=W[row]
    t=np.zeros_like(s);t[:,2:]=1
    x=P['execute'](rng,0,a,s,t,u,z,False,(np.ones(n,int),b))
    ix=x@3**np.arange(5,-1,-1)
    y=rng.random(n)<R[ix,d]
    val=np.zeros((13,81,3))
    np.add.at(val,(row,(3*a+b)*9+3*z+u,d),y-.5)
    val*=13*81*3/n
    cell=(3*X[:,0]+X[:,1])*9+3*Z+(W@X[:,2:5].T)%3
    total=val[np.arange(13)[:,None],cell].sum(0)
    avg=total[np.argsort(cell[0]//3)].reshape(27,27,3).mean(1)
    return .5+total-12./13*avg[cell[0]//3]
def compare(seed,n):
    R,D=c['world'](seed)
    empirical=read(seed+1000,R.mean(1),n)
    code=a['align'](empirical)
    g=m['scores'](a['remap'](empirical,code))
    h=m['solve'](g,'unrestricted')
    aligned=R[np.arange(729)[:,None,None],np.arange(9)[None,:,None],code[Z,None,:]]
    exact=bool((code[Z,c['target'](h)]==D).all())
    first,rate=c['serve'](seed+300,h,aligned,24300)
    mask=c['assignment'](rate)
    table=aligned[np.arange(729),:,c['target'](h)].reshape(9,81,9).mean(1).T
    final,_=c['serve'](seed+400,h,aligned,8100,mask)
    return dict(seed=seed,n=n,first=float(table.mean()),final=float((table*mask).sum()/27),
        obs_first=first,obs_final=final,exact=exact)
if __name__=='__main__':
    stats=[];rows=[]
    for n in [24300,97200]:
        r=[compare(i,n) for i in range(19400,19432)]
        rows.extend(r);s=dict(n=n,exact=sum(x['exact'] for x in r),
            first=np.mean([x['first'] for x in r]),final=np.mean([x['final'] for x in r]),
            obs_first=sum(x['obs_first'] for x in r),obs_final=sum(x['obs_final'] for x in r))
        stats.append(s);print(s,flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=stats,results=rows),indent=2),
        encoding='utf8')
