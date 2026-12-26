"""Two erased-prefix generations with held-out handwritten digits and synthetic audits."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
import sklearn

WORLDS=64
J=256
L=4
TRAIN=65536
VALID=4096
TEST=8192
SEED=673509
RATE=.70
GATE=.05

def sign(t):
    return np.where(t>=0,1,-1)

def project(x,W):
    x=x-x.mean(axis=1,keepdims=True)
    return sign(x@W)

def channel(rng,src,old,layout):
    # Only the current x and the public probe j are used by src.
    u=rng.choice([-1,1],size=len(src))
    coin=rng.choice([-1,1],size=len(src))
    if old is None:
        return np.stack((u,u*src,coin))
    if layout=='tetra':
        return np.stack((u,coin,u*coin*old))
    return np.stack((u,u*old,u*src))

def expose(rng,features,target,ctx,task,previous,n,kind,probe=None):
    # This simulator alone has access to source and hidden target at audit time.
    i=rng.integers(len(features),size=n)
    j=rng.integers(J,size=n)
    z=features[i,j] if probe is None else sign(features@probe)[i]
    past=None if previous is None else sign(features@previous)[i]
    s=channel(rng,z,past,kind)
    if past is not None:
        assert np.array_equal(np.prod(s if kind=='tetra' else s[:2],axis=0),past)
    v=rng.standard_normal((n,L))
    outcome=target[i]*sign((v*task[ctx[i]]).sum(axis=1))
    y=outcome*sign(RATE-2*rng.random(n)+1)
    # Keep full inputs in a separate privileged branch. Only caller of full_fit uses i.
    archive=j,s,v,y
    return archive,i

def unpack(rec,kind):
    j,s,v,y=rec
    u,t,w=s
    if kind=='initial':
        b=u*t
        past=None
    else:
        b=u*t if kind=='stale' else u*w
        past=np.prod(s,axis=0) if kind=='tetra' else u*t
    if past is None or kind=='ignore':
        psi=v
    else:
        psi=np.hstack(((past<0)[:,None]*v,(past>0)[:,None]*v))
    return j,b,y,psi

def fit(rec,kind,privileged=None):
    j,b,y,psi=unpack(rec,kind)
    cols=psi.shape[1]
    if privileged is None:
        count=np.maximum(1,np.bincount(j,minlength=J))
        obs=psi*(b*y)[:,None]
        C=np.stack([np.bincount(j,weights=a,minlength=J) for a in obs.T],axis=1)/count[:,None]
        # Same information regression, one saturated indicator per public version.
        alt=np.zeros((J,cols))
        np.add.at(alt,j,obs)
        assert np.array_equal(C,alt/count[:,None])
    else:
        i,features=privileged
        tmp=np.zeros((len(features),cols))
        np.add.at(tmp,i,psi*y[:,None])
        C=features.T@tmp/len(i)
    U,_,V=np.linalg.svd(C,full_matrices=False)
    return U[:,0],V[0]

def evaluate(data,truth,dirs,prior,fit_pair,kind,seed):
    features,target,ctx,task=data
    old=None if prior is None else prior[0]
    g,h=fit_pair
    # New random versions are unnecessary in independent confirmation: a fixed candidate
    # is itself a legitimate probe. Deploy only the candidate if it passes.
    val=expose(np.random.default_rng(seed),features,target,ctx,task,old,
               VALID,'rect',probe=g)[0]
    _,message,y,psi=unpack(val,'initial' if old is None else ('ignore' if kind=='ignore' else 'rect'))
    quality=np.mean(message*y*sign(psi@h))
    approved=bool(quality>GATE)
    # Fresh deployment law. On rejection choose a fair random sign (expected success 0.5).
    test_features,target,ctx,task=truth
    i,v=dirs
    true_action=target[i]*sign((v*task[ctx[i]]).sum(axis=1))
    pred=sign(test_features@g)
    if len(h)==L:
        action=pred[i]*sign(v@h)
    else:
        co=(sign(test_features@old)[i]>0).astype(int)
        action=pred[i]*sign((v*h.reshape(2,L)[co]).sum(axis=1))
    return [quality,approved,.5+RATE/2*np.mean(action*true_action)*approved,
            np.mean(action==true_action),.5+abs(np.mean(pred*target))/2]

def world(X,y,w):
    rng=np.random.default_rng([SEED,w])
    # Jointly balanced hidden groups; the second is balanced within the first.
    perm=rng.permutation(8)
    f1=sign(perm-3.5)[y]
    f2=sign((perm%4)-1.5)[y]
    task1=rng.standard_normal((1,L))
    task2=np.linalg.qr(rng.normal(size=(L,2)))[0].T
    W=rng.normal(size=(X.shape[1],J))
    features=project(X,W)
    order=rng.permutation(len(X))
    train,valid,test=np.split(order,[int(.60*len(X)),int(.80*len(X))])
    i=rng.integers(len(test),size=TEST)
    dirs=(i,rng.normal(size=(TEST,L)))
    def split(target,ctx,task):
        return [(features[z],target[z],ctx[z],task) for z in (train,valid,test)]
    d1=split(f1,np.zeros(len(X),int),task1)
    d2=split(f2,(f1>0).astype(int),task2)
    def record(data,t,old,kind):
        A=data[0]
        return expose(np.random.default_rng([SEED,w,t]),*A,old,TRAIN,kind)
    one,raw1=record(d1,1,None,'initial')
    c1=fit(one,'initial')
    ref1=fit(one,'initial',(raw1,d1[0][0]))
    table={}
    def run(name,d,prior,model,kind):
        table[name]=evaluate(d[1],d[2],dirs,prior,model,kind,[SEED,w,100+int(prior is not None)])
        if prior is not None and not table['full1' if name=='full2' else 'agent1'][1]:
            table[name][1:3]=[False,.50]
    run('agent1',d1,None,c1,'initial')
    run('full1',d1,None,ref1,'initial')
    two,_=record(d2,2,c1[0],'rect')
    tetra,_=record(d2,2,c1[0],'tetra')
    full2,raw2=record(d2,2,ref1[0],'rect')
    for mode in ['rect','stale','ignore','tetra']:
        run(mode,d2,c1,fit(tetra if mode=='tetra' else two,mode),mode)
    run('full2',d2,ref1,fit(full2,'rect',(raw2,d2[0][0])),'rect')
    # Zero conditional signal. Confirmation is generated afresh under the same null.
    blank=(*two[:3],rng.choice([-1,1],size=TRAIN))
    g,h=fit(blank,'rect')
    V=d2[1]
    validation=expose(rng,*V,c1[0],VALID,'rect',probe=g)[0]
    _,m,_,p=unpack(validation,'rect')
    table['null_accept']=bool(np.mean(rng.choice([-1,1],size=VALID)*m*sign(p@h))>GATE)
    return table

def run():
    X,y=load_digits(n_class=8,return_X_y=True)
    # No identical pixel vector may leak from one partition to another.
    _,idx=np.unique(X,axis=0,return_index=True)
    X,y=X[idx],y[idx]
    rows=[world(X,y,w) for w in range(WORLDS)]
    stats={}
    for name in rows[0]:
        if name=='null_accept':continue
        a=np.array([r[name] for r in rows],float)
        stats[name]=dict(zip(['validation','admission','success','agreement','concept_agreement_best_orientation'],a.mean(axis=0).tolist()))
        stats[name]['success_se']=float(a[:,2].std(ddof=1)/np.sqrt(WORLDS))
        paired=np.array([r['rect'][2] for r in rows])-a[:,2]
        stats[name]['rect_minus_method']=float(paired.mean())
        stats[name]['paired_se']=float(paired.std(ddof=1)/np.sqrt(WORLDS))
    return dict(sklearn=sklearn.__version__,numpy=np.__version__,seed=SEED,worlds=WORLDS,
        images=len(X),features=J,task_dim=L,discovery=TRAIN,validation=VALID,test=TEST,gate=GATE,signal=RATE,
        stats=stats,null_accepts=sum(r['null_accept'] for r in rows),raw=rows)
if __name__=='__main__':
    out=run()
    print(out['images'],out['null_accepts'])
    for key,line in out['stats'].items():print(key,*[round(x,5) for x in line.values()])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
