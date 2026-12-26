"""Robustness checks. Simulate exact distributions of the per-row sums by multinomials.
Avoid allocating one Python object per request. No extra credit for simulations.
"""
import json
from credit import *
from study import calendar,chain
from residual import start,finish,recover,scalar_start,scalar_finish,layout,scalar_reader


def accounting():
    # Small-array, bit-defined controller layout. Figures exclude host interpreter and allocator.
    d,m,k,t=128,4,8,4
    L,p,W=params(d,m,k,t)
    roots=sum(min(size(l,m),W) for l in range(L))
    active=k*(m*8+2)
    protected=(k-1)*2
    meta=64
    # DP cost-only recursive passes, redo the two children after choosing the split.
    # Each frame can keep the left table, right, and parent's value and split index, and local directions.
    scratch=L*(3*(k+1)*8+3*m*8+2*(k+1)+32)+128
    return dict(counters=roots,payload=roots*4,live=active,coordinate_list=protected,header=meta,
                persistent=roots*4+active+protected+meta,work_upper_layout=scratch,
                total=roots*4+active+protected+meta+scratch,
                tag_bits=11,packed_count=(roots*4*8)//10,packed_with_extra=(4096*8)//10)


def scalar_check():
    d,m,k,t=128,4,8,4
    L,p,W=params(d,m,k,t)
    rng=np.random.default_rng(55)
    n=256
    leaves=chain(6,0,m)
    model=(d,m,t,p,.25,plan(leaves,L,'hot'))
    tag=nonce(1201,n,L,W,.25)
    x=rng.integers(d,size=n)
    q=rng.integers(m,size=n)
    c=np.where(x%3,1,-1)
    a=issue(x,q,np.where(c>0,.75,.25),tag,model,rng.random(n))
    # Ground truth batch is external. On its second half, a changed deployed policy uses reversed signs.
    c[n//2:]*=-1
    a=issue(x,q,np.where(c>0,.75,.25),tag,model,rng.random(n))
    y=(a==np.where(x%7,-1,1)).astype(np.int8)
    spec=layout(model,n)
    tmp=[np.zeros(w,np.int32) for w,_ in spec]
    for i in range(n):
        scalar_start(tmp,int(x[i]),int(q[i]),int(c[i]),tuple(int(t[i]) for t in tag),model,spec)
    vec=start(x,q,c,tag,model)
    assert all(np.array_equal(a,b) for a,b in zip(vec,tmp))
    for i in rng.permutation(n):
        scalar_finish(tmp,tuple(int(t[i]) for t in tag),int(y[i]),spec)
    finish(vec,tag,y,model,n)
    assert all(np.array_equal(a,b) for a,b in zip(vec,tmp))
    plain=recover(vec,model,n)
    read=scalar_reader(tmp,model,n)
    for l,layer in enumerate(plain):
        for j,val in enumerate(layer):
            assert np.allclose(read(l,j),val)
    out=fast_optimize(expand(plain),leaves,k,0,.00245)
    # Perfect prediction must cancel every random correction, for every trial.
    perfect=[]
    for seed in (638,922):
        tk=nonce(seed,n,L,W,.25)
        act=issue(x,q,.25,tk,model,rng.random(n))
        tvec=start(x,q,c,tk,model)
        finish(tvec,tk,(act==c).astype(np.int8),model,n)
        perfect.append(tvec)
    assert all(np.array_equal(a,b) for a,b in zip(*perfect))
    return dict(inputs=n,aggregates=sum(len(v) for v in tmp),decoded=d*m,active_leaves=len(out),
                shuffled_agree=True,perfect_cancellation=True,midbatch_change=True)


def estimator(seed,n,rho,anchored='hot'):
    # Test the capacity/noise tradeoff on the known two-world family.
    # One task queries one of two neighboring days and one of four fields.
    # Success means matching an independently noisy signed rule, accuracy (1+rho)/2.
    rng=np.random.default_rng(seed)
    d,m,k,t=128,4,8,4
    L,p,W=params(d,m,k,t)
    old=chain(6,0,m)
    plan0=plan(old,L,anchored)
    code=(d,m,t,p,.25,plan0)
    l=6
    vec=np.zeros(size(l,m))
    vec[0]=.2
    for b in range(5):
        v=(-b)%5
        if v<4:
            for c in range(4):
                vec[4*(5+b)+c]=-.05*sign(c&v)
    # With X hidden and no prior predictor, conditional mean of the signed score is H vec.
    H=bit(l,np.arange(W)[:,None],np.arange(size(l,m))[None,:],m,t,p,plan0[l])
    means=(H@vec)*rho
    # One coordinate is observed by uniform row and random phase. Marginal sign mean:
    m0=float(means@H[:,0]/W)
    hits=rng.binomial(n,.5/L,5000)
    r=2*rng.binomial(hits,(1+m0)/2)-hits
    return float(np.mean((r>0)+.5*(r==0)))


def sample_counts(n,rep,rng,rho):
    # Compressed raw log comparator gets the address and corrected sign of each retained task.
    # Under iid input, count of target events among retained tasks is binomial.
    hit=rng.binomial(n,.2,rep)
    v=2*rng.binomial(hit,(1+rho)/2)-hit
    return float(np.mean((v>0)+.5*(v==0)))


def sweep():
    # Calendar slices have d=128 x m=4 addresses. Initial no-prior window only.
    d,m,k,t=128,4,8,4
    L,p,W=params(d,m,k,t)
    sizes=[min(size(l,m),W) for l in range(L)]
    prev=[(0,0,np.zeros(m))]
    tables=calendar(d)
    truthmass=truth(tables[2023]/(d*m))
    nxt=tables[2024]
    H=[bit(l,np.arange(w)[:,None],np.arange(size(l,m))[None,:],m,t,p,()) for l,w in enumerate(sizes)]
    output=[]
    for rho in (1.,.3):
        for n in (32768,262144,1048576):
            # 32-bit bound: n*(1+2*1024) just exceeds int32 at 2^20. At c=0 the actual bound is n*1024.
            assert n*1024<2**31
            means=np.concatenate([mat@v.ravel()*rho for mat,v in zip(H,truthmass)])
            chance=np.concatenate([np.full(w,.5/(L*w)) for w in sizes]+[np.array([.5])])
            rng=np.random.default_rng(2027)
            rows=[]
            for _ in range(100):
                count=rng.multinomial(n,chance)[:-1]
                total=2*rng.binomial(count,(1+means)/2)-count
                parts=np.split(total,np.cumsum(sizes)[:-1])
                G=expand([((v@mat)*(2*L/n)).reshape(-1,m) for v,mat in zip(parts,H)])
                opts=[G]
                for b in (819,3276):
                    sampled=rng.multinomial(b,np.full(d*m,1/(d*m)))
                    signed=2*rng.binomial(sampled,(1+rho*tables[2023].ravel())/2)-sampled
                    opts.append(signed.reshape(d,m)/b)
                # Report prediction on new clean labels; fee in clean units.
                row=[]
                for v in opts:
                    trained=fast_optimize(v,prev,k,0,.004*rho)
                    acc=np.mean((lookup(trained,np.arange(d),d)>0)==(nxt>0))
                    row.append(float(acc))
                rows.append(row)
            arr=np.array(rows)
            output.append(dict(rho=rho,events=n,mean=arr.mean(axis=0).tolist(),sd=arr.std(axis=0,ddof=1).tolist()))
    return output


if __name__=='__main__':
    rng=np.random.default_rng(226)
    print(json.dumps(dict(layout=accounting(),scalar=scalar_check(),calendar=sweep(),
        signs=[dict(n=n,rho=r,hot=estimator(128,n,r),fixed=estimator(128,n,r,'cold'),
                    wrong=estimator(128,n,r,'shift'),packed=sample_counts(819,5000,rng,r))
               for r in (1.,.1) for n in (32768,262144,1048576)]),indent=2))
