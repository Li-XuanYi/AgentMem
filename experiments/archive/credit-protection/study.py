"""Reproducible auditing. Environment and vectorized oracle are not learner state."""
import json
from datetime import date,datetime,timedelta
from zoneinfo import ZoneInfo
import tzdata
from credit import *


def chain(h,node,m):
    # Split one path completely, with one sibling left behind at each cut.
    out=[]
    for a in range(1,h+1):
        out.append((a,(node>>(h-a))^1,np.zeros(m)))
    out.append((h,node,np.zeros(m)))
    return sorted(out,key=lambda z:z[1]/(1<<z[0]))


def witness():
    d,m,k,t=128,4,8,4
    L,p,W=params(d,m,k,t)
    assert p==5
    boot=chain(6,0,m)
    # On one detail level a nonzero cold direction that has zero expected score for every row.
    l=6
    z=np.zeros(size(l,m),dtype=int)
    z[0]=4
    for b in range(p):
        v=(-b)%p
        if v<t:
            for c in range(t):
                z[t*(p+b)+c]=-int(sign(c&v))
    X=np.flatnonzero(z)
    checks={}
    for mode in ('cold','hot','shift'):
        book=plan(boot,L,mode)
        H=bit(l,np.arange(W)[:,None],X[None,:],m,t,p,book[l])
        out=H@z[X]
        checks[mode]=[int(np.max(np.abs(out))),float(H[:,0]@out/W/np.abs(z).sum())]
        if mode=='hot':
            assert np.allclose(H[:,0]@H[:,1:],0) and checks[mode][1]==.2
        else:
            assert np.all(out==0)
    # Two contexts, direct whole-table and one patch are the same coin coupling.
    # Enumerate all outcomes for non-uniform probabilities via 16 subcoins.
    pm=[]
    for wanted in (5,11):
        count=0
        for trial in range(2):
            for r in (-1,1):
                for h in (-1,1):
                    for j in range(8):
                        a=r*h if trial else (1 if j<wanted-4 else -1)
                        count+=int(a==1)
        assert count/64==wanted/16
        pm.append(count/64)
    tested=0
    cold={}
    maxprotect=0
    for h in range(1,L):
        for node in range(1<<h):
            B=plan(chain(h,node,m),L,'hot')
            for l in range(1,L):
                N=size(l,m)
                if N<=W or not B[l]:
                    continue
                used=np.repeat(B[l],m)*m+np.tile(np.arange(m),len(B[l]))
                H=bit(l,np.arange(W)[:,None],np.arange(N)[None,:],m,t,p,B[l])
                prod=H[:,used].T@H
                assert np.all(prod==W*np.eye(N,dtype=int)[used])
                tested+=int(prod.size)
                maxprotect=max(maxprotect,len(used))
    for l in range(L):
        N=size(l,m)
        width=min(N,W)
        H=bit(l,np.arange(width)[:,None],np.arange(N)[None,:],m,t,p,())
        cold[l]=[N,width,float(np.max(abs(H.T@H/width-np.eye(N))))]
    rng=np.random.default_rng(44)
    n=2048
    x,q=rng.integers(d,size=n),rng.integers(m,size=n)
    tag=nonce(8,n,L,W,.25)
    model=(d,m,t,p,.25,plan(boot,L,'hot'))
    a=issue(x,q,np.where(q%2,.6875,.3125),tag,model,rng.random(n))
    y=(a==np.where(x%8<5,1,-1)).astype(int)
    # Late random receipt order. No signature or key passed to settle.
    order=rng.permutation(n)
    v=settle(tuple(a[order] for a in tag),y[order],m,t,L)
    assert all(np.array_equal(a,b) for a,b in zip(v,settle(tag,y,m,t,L)))
    measured=decode(v,model,n)
    read=stream_read(v,model,n)
    for l,a in enumerate(measured):
        for j,row in enumerate(a):
            assert np.allclose(read(l,j),row)
    assert all(np.allclose(x,y) for x,y in zip(measured,truth(expand(measured))))
    for fee in (.01123,.00581,.02099):
        baseline=optimize(d,m,k,read,boot,0,fee)
        ref=fast_optimize(expand(measured),boot,k,0,fee)
        assert structure(ref)==structure(baseline)
        for aa,bb in zip(baseline,ref):
            assert np.allclose(aa[-1],bb[-1])
    return dict(null_worlds=checks,verified_behavior=pm,orthogonality_checks=tested,
                peak_protected_in_chain=maxprotect,all_cold=[v for v in cold.values()],
                asynchronous_checks=True,stream_decode_coordinates=d*m,tree_matches=3)


def timezone_rules(d,names,year):
    # Fixed offsets from the first day of January and July form two safe read options.
    table=np.zeros((d,len(names)),np.int8)
    for q,name in enumerate(names):
        tz=ZoneInfo(name)
        def offset(x):
            return x.replace(tzinfo=tz).utcoffset()
        a,b=offset(datetime(year,1,1,12)),offset(datetime(year,7,1,12))
        assert a!=b
        for j in range(d):
            day=datetime(year,1,1,12)+timedelta(days=int(365*(j+.5)/d))
            c=offset(day)
            assert c in (a,b)
            table[j,q]=1 if c==b else -1
    return table


def calendar(d):
    zones=['America/New_York','Europe/Berlin','Australia/Sydney','Pacific/Auckland']
    return {y:timezone_rules(d,zones,y) for y in range(2020,2026)}


def exact_summary(x,q,a,reward,prob,d,m):
    # Standard inverse-probability estimate for arbitrary binary potential outcomes.
    s=(reward-.5)*np.where(a>0,1/prob,-1/(1-prob))
    return effects(x,q,s,d,m)


def scores(G,leaves):
    d,m=G.shape
    return float(np.sum(G*(lookup(leaves,np.arange(d),d)>0)))


def packed(Gamma,n,x,q,prob,Y,a,d,m,bytes_avail,method):
    # For the deterministic verifiers exactly one read succeeds, so the observed
    # correctness bit and action identify the oracle sign on the sampled event.
    fields=(d*m).bit_length()-1
    if method=='packed':
        count=min(n,bytes_avail*8//(fields+1))
        i=np.arange(count,dtype=int)*n//count
    if method=='ttl':
        count=min(n,bytes_avail*8//(fields+1))
        i=np.arange(n-count,n)
    return effects(x[i],q[i],a[i]*(2*Y[i]-1),d,m)


def oracle_mass(Y,d,m):
    return Y.astype(float)/(d*m)


def run_stream(seed,source,mode,n=32768,d=128,m=4,k=8,t=4,gamma=.25,fee=.004,prior=0.):
    use_residual=mode.startswith('res_')
    mode=mode.removeprefix('res_')
    L,p,W=params(d,m,k,t)
    rng=np.random.default_rng(seed)
    leaves=[(0,0,np.zeros(m))]
    totals=Counter()
    rows=[]
    nbytes=4*sum(min(W,size(l,m)) for l in range(L))
    if source=='calendar':
        data=CAL
        blocks=[(data[y],data[y+1]) for y in range(2020,2025)]
    else:
        data=scenario(d,m)
        blocks=[(y,y) for y in data]
    for episode,(target,future) in enumerate(blocks):
        x=rng.integers(d,size=n)
        q=rng.integers(m,size=n)
        old=sign_policy(leaves,x,q,d)
        prob=np.where(old>0,1-gamma,gamma)
        tag=nonce(seed*1000+episode,n,L,W,gamma)
        coins=rng.random(n)
        plan_mode={'rotating':'shift','fixed':'cold'}.get(mode,mode)
        hot=plan(leaves,L,plan_mode)
        if mode=='rotating':
            hot=[tuple(sorted((j+episode+1)%(1<<max(0,l-1)) for j in row)) for l,row in enumerate(hot)]
        model=(d,m,t,p,gamma,hot)
        if mode in ('packed','ttl','full'):
            a=np.where(coins<prob,1,-1)
        else:
            a=issue(x,q,prob,tag,model,coins)
        if use_residual:
            from residual import start,finish,recover
            prediction=old if episode else np.zeros_like(old)
            state=start(x,q,prediction,tag,model)
        Y=(a==target[x,q]).astype(np.int8)
        if use_residual:
            finish(state,tag,Y,model,n)
            G=expand(recover(state,model,n))
        elif mode in ('ttl','packed'):
            G=packed(gamma,n,x,q,prob,Y,a,d,m,nbytes,mode)
        elif mode=='full':
            G=effects(x,q,a*(2*Y-1),d,m)
        elif mode=='ideal':
            G=oracle_mass(target,d,m)
        else:
            v=settle(tag,Y,m,t,L)
            assert sum(row.nbytes for row in v)==nbytes
            G=expand(decode(v,model,n))
        nxt=fast_optimize(G,leaves,k,prior,fee)
        pair_old=lookup(leaves,np.arange(d),d)>0
        pair_new=lookup(nxt,np.arange(d),d)>0
        truth_next=future>0
        stale=pair_old!=truth_next
        true=oracle_mass(target,d,m)
        # Does a field at an existing leaf get the direction of a fresh update wrong?
        old_errors=old_checks=0
        for h,j,score in leaves:
            sl=slice(j*d//(1<<h),(j+1)*d//(1<<h))
            actual=true[sl].sum(0)
            old_errors+=int(((abs(actual)>1e-12)&(G[sl].sum(0)*np.sign(actual)<=1.e-12)).sum())
            old_checks+=int((abs(actual)>1e-12).sum())
        old_internal={(h,j) for h,row in enumerate(plan(leaves,L,'hot')) for j in row}
        new_internal={(h,j) for h,row in enumerate(plan(nxt,L,'hot')) for j in row}
        drop=len(old_internal-new_internal)
        add=len(new_internal-old_internal)
        totals.update(birth=len(structure(nxt)-structure(leaves)),split=add,merge=drop,
                      removed=len(structure(leaves)-structure(nxt)),
                      saturated_replacement=int(drop>0 and add>0 and len(leaves)==k),
                      old_errors=old_errors,old_checks=old_checks,
                      corrected=int((stale & (pair_new==truth_next)).sum()),
                      changed=int(stale.sum()))
        acc=float(np.mean(pair_new==truth_next))
        rows.append([acc,acc-fee*(len(nxt)-1),len(nxt),add,drop])
        leaves=nxt
    return np.mean(rows,axis=0),totals,rows


def scenario(d,m):
    out=[]
    for j in range(8):
        y=np.full((d,m),-1,dtype=np.int8)
        start=[0,0,32,32,16,64,64,0][j]
        y[start:start+32,0]=1
        y[:64,1]=1
        y[(64 if j<4 else 0):(96 if j<4 else 32),2]=1
        if j in (1,2,5,6):
            y[80:96,3]=1
        out.append(y)
    return out


from collections import Counter
def run_all(num=12):
    global CAL
    CAL=calendar(128)
    result={'tzdata':tzdata.__version__,'verification':witness(),'seeds':[101,100+num]}
    for source in ('calendar','constructed'):
        result[source]={}
        for mode in ('hot','fixed','rotating','res_hot','res_fixed','res_rotating','packed','ttl','full','ideal'):
            outcomes=[run_stream(i,source,mode) for i in range(101,101+num)]
            vals=np.array([row[0] for row in outcomes])
            t=sum((row[1] for row in outcomes),Counter())
            result[source][mode]=dict(accuracy=vals[:,0].mean(),net=vals[:,1].mean(),slots=vals[:,2].mean(),
                                       existing_errors=t['old_errors']/t['old_checks'],
                                       corrected=t['corrected']/t['changed'],counters=dict(t),
                                       by_seed=vals[:,0].tolist(),first_trace=outcomes[0][2])
    return result

if __name__=='__main__':
    print(json.dumps(run_all(),indent=2))
