"""A single stationary binary outcome. First control births the evidence for a second.
The public stream tape is independent of each request. No checkpoint or re-execution.
"""
from pathlib import Path
import json,runpy
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
m=runpy.run_path(str(Path(__file__).with_name('pool-cancel.py')))
P=m['P'];X=P['X'];Z=P['Z'];W=m['W'];target=m['target']
def world(seed):
    rng=np.random.default_rng(seed)
    # Three anonymous downstream menus, signed independently as a group.
    order=rng.permutation(3);sign=rng.choice([-1,1]);shift=rng.integers(3,size=3)
    U=(sign*(X[:,2+order]-X[:,5,None])+Z[:,None]+shift[None,:])%3
    s=(X[:,0]+X[:,1])%3
    D=U[np.arange(729),s]
    # Nine client types. No type or early pair is intrinsically privileged.
    phi=np.stack([rng.permutation(np.arange(9)%3) for _ in range(3)])
    A=(X[:,0]-X[:,1])%3
    phases=(A[:,None,None,None]+U[:,:,None,None]-phi[None,:,:,None]-np.arange(3))%3
    R=.26+.46*(D[:,None,None]==np.arange(3))+.08*np.where(phases==0,1.,-.5).sum(1)
    assert R.min()>=0 and R.max()<=1
    R0=R.mean(1)
    assert all(np.max(abs(P['project'](R[:,e])-R0))<1e-9 for e in range(9))
    return R,D
def operator(h):
    density=3*(target(h)[:,None]==np.arange(3)).astype(float)
    freq=P['freq']
    S=np.fft.fftn((density-1).reshape((3,)*7),axes=tuple(range(6))).reshape(729,3)
    assert abs(S[freq==0]).max()<1e-8
    inv=S/np.maximum(freq,1)[:,None]
    v=np.fft.ifftn(inv.reshape((3,)*7),axes=tuple(range(6))).real.reshape(729,3)
    read=np.zeros((75,27,3))
    for j,row in enumerate(P['labels']):np.add.at(read[j],row,v/27)
    assert np.max(abs(read[np.arange(75)[:,None],P['labels']].sum(0)-(density-1)))<1e-9
    norm=np.sqrt((read**2).mean((1,2)))
    norm[norm<1e-11]=0
    pi=norm/norm.sum()
    return read,pi,float(norm.sum()**2/4),float((norm**2).sum()*75/4)
def validate(seed,R,read,pi,n):
    rng=np.random.default_rng(seed)
    plan=rng.choice(75,size=n,p=pi)
    a,u,z,d=rng.integers(3,size=(4,n))
    x=P['execute'](rng,P['A'][plan],a,P['B'][plan],P['T'][plan],u,z,True)
    y=rng.random(n)<R[x@3**np.arange(5,-1,-1),rng.integers(9,size=n),d]
    return float(np.mean((y-.5)*read[plan,9*z+3*a+u,d]/pi[plan]))
def assignment(rate):
    rows=np.repeat(np.eye(9),9,axis=1)
    cols=np.tile(np.eye(9),(1,9))
    assignment=LinearConstraint(np.concatenate([rows,cols]),3,3)
    sol=milp(-rate.ravel(),integrality=np.ones(81),bounds=Bounds(0,1),constraints=[assignment])
    assert sol.success
    return np.rint(sol.x).astype(int).reshape(9,9)
def serve(seed,h,R,n,mask=None):
    rng=np.random.default_rng(seed)
    e=rng.integers(9,size=n)
    if mask is None:i=rng.integers(9,size=n)
    else:
        choices=np.where(mask)[1].reshape(9,3)
        i=choices[e,rng.integers(3,size=n)]
    a,v=i//3,i%3
    w=np.zeros((n,6),dtype=np.int16);w[:,2:5]=W[h[i]//3]
    t=np.zeros_like(w);t[:,2:]=1
    d,z=rng.integers(3,size=(2,n))
    u=(d-h[i]%3)%3
    x=P['execute'](rng,0,a,w,t,u,z,False,(np.ones(n,int),v))
    ix=x@3**np.arange(5,-1,-1)
    assert (target(h)[ix]==d).all()
    y=rng.random(n)<R[ix,e,d]
    count=np.bincount(e*9+i,minlength=81)
    hits=np.bincount(e*9+i,weights=y,minlength=81)
    return int(y.sum()),((hits+1)/(count+2)).reshape(9,9)
def run(seed):
    R,D=world(seed)
    # Marginalize client type exactly. Only the anonymous assignment rule depends on type.
    log=P['logging'](seed+100,R.mean(1),24300)
    h=m['solve'](m['scores'](P['read'](log,24300)))
    read,pi,bound,uniform=operator(h)
    n=4096
    delta=validate(seed+200,R,read,pi,n)
    lower=delta-float(np.sqrt(19*bound/n))
    out=dict(seed=seed,h=h.tolist(),old=float(R.mean()),plans=np.where(pi>0)[0].tolist(),
             var=bound,unif_var=uniform,delta=delta,lower=lower,activate=lower>0,
             exact=bool((target(h)==D).all()))
    if lower<=0:return out
    first,rate=serve(seed+300,h,R,24300)
    mask=assignment(rate)
    # Verify expected value of the assignment on all possible task tuples.
    table=R[np.arange(729),:,target(h)].reshape(9,81,9).mean(1).T
    optimum=assignment(table)
    gx=float((table*mask).sum()/27)
    deploy,_=serve(seed+400,h,R,8100,mask)
    out.update(members=mask.tolist(),first_obs=first,final_obs=deploy,
        first=float(table.mean()),final=gx,oracle=float((table*optimum).sum()/27),
        first_n=24300,final_n=8100,full_pairs=int((mask*optimum).sum()))
    return out
if __name__=='__main__':
    results=[run(8880+i) for i in range(16)]
    ok=[r for r in results if r['activate']]
    stats=dict(seeds=len(results),exact=sum(x['exact'] for x in results),
        activate=len(ok),min_lower=min(r['lower'] for r in results),
        menus=[len(r['plans']) for r in results])
    if ok:
        for key in ['first','final','oracle','var','unif_var','old']:
            stats[key]=float(np.mean([r[key] for r in ok]))
        for key in ['first_n','final_n','first_obs','final_obs','full_pairs']:
            stats[key]=int(sum(r[key] for r in ok))
    print(stats)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=stats,results=results),
        indent=2),encoding='utf8')
