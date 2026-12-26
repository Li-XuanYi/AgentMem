"""Active design of delayed probes for repairable in-flight histories.
All simulator replies are one terminal bit; no internal state is read.
"""
from itertools import product, combinations
from math import comb,log2
from pathlib import Path
import json, random
import numpy as np

def run(word,s,b,v):
    x=y=0
    for e in word:
        if e<0:x=0;continue
        y^=(v>>e)&x
        x=(((s>>e)&x)^((b>>e)&1))
    return y

def block(i,T,j):
    z=(-1,)
    return (i,)+T+(j,)+z+(i,)+T+z+T+(j,)+z+T+z

def compile_truth(f,m,i,j,perm):
    # Eliminate monomials in increasing degree. f is the requested predicate.
    a=list(map(int,f))
    for r in range(m):
        for s in range(1<<m):
            if (s>>r)&1:a[s]^=a[s^(1<<r)]
    w=()
    for s,val in enumerate(a):
        if val:
            w+=block(i,tuple(perm[r] for r in range(m) if s>>r&1),j)
    return w,sum(a)

def ball_map():
    # A constructive tiling. Each vertex has one center among itself and
    # its seven neighbors. No task data or future transfer values enter here.
    def color(x):
        a=0
        for bit in range(7):
            if x>>bit&1:a^=(bit+1)
        return a
    centers=[s for s in range(128) if not color(s)]
    ids=[centers.index(s if not color(s) else s^(1<<(color(s)-1))) for s in range(128)]
    assert len(centers)==16
    return ids,centers

def grow(C,m,h):
    p=set(C)
    for j in range(h):p.update({x^(1<<i) for x in p for i in range(m)})
    return p

def ledger(word,m,candidates):
    # Physical bit counts refer to the ideal packed suffix matrix,
    # not the Python container. Auxiliary x is charged separately.
    S=np.array(sorted(candidates),dtype=np.uint64)
    X=np.zeros(len(S),dtype=np.uint64); M=np.zeros((len(S),m),dtype=np.uint64)
    for e in word:
        if e<0:X[:]=0;continue
        M[:,e]^=X
        X=X*((S>>e)&1)^np.uint64(1<<e)
    return {int(s):[int(q) for q in z] for s,z in zip(S,M)}

def answer(c,b,v):
    return sum((t&b).bit_count() for j,t in enumerate(c) if v>>j&1)%2

def check():
    ids,centers=ball_map()
    masks=np.arange(128)
    script=[];rnd=random.Random(810577)
    i,j=2,5
    for k in range(4):
        f=[(u>>k)&1 for u in ids]
        w,n=compile_truth(f,7,i,j,range(7))
        for s in range(128):
            for _ in range(3):
                b=rnd.randrange(128)|1<<i;v=rnd.randrange(128)|1<<j
                assert run(w,s,b,v)==f[s]
        script.append(dict(terms=n,steps=len(w)))
    # Single-block class size and every one-neighborhood.
    assert all(len(grow([s for s in range(128) if ids[s]==idx],7,1))==29 for idx in range(16))
    assert len(grow(range(8),7,1))==40
    one=0; tested=0;new_credit=0;first=[]
    for trial in range(12):
        m=14;s=rnd.randrange(1<<m);b0=rnd.randrange(1,1<<m);v0=rnd.randrange(1,1<<m)
        # One-time calibration knows the boundaries but not the tool meanings.
        hits=[(i,j) for i in range(m) for j in range(m) if run(block(i,(),j),s,b0,v0)]
        i,j=hits[0]
        assert i==(b0&-b0).bit_length()-1 and j==(v0&-v0).bit_length()-1
        learned=[]
        for p in (0,7):
            idx=0
            for k in range(4):
                w,_=compile_truth([(v>>k)&1 for v in ids],7,i,j,range(p,p+7))
                idx|=run(w,s,b0,v0)<<k
            learned.append([x for x in range(128) if ids[x]==idx])
        cell=[x|(y<<7) for x in learned[0] for y in learned[1]]
        assert len(cell)==64 and s in cell
        envelope=grow(cell,m,2)
        assert len(envelope)==sum([64,2*8*21,21*21,2*8*35])
        word=tuple(rnd.randrange(-1,m) for _ in range(2500))
        receipt=ledger(word,m,envelope)
        # Only the verifier retains word. The learner sees only receipt.
        # Now release remaining control responses, then unrelated new jobs.
        disclosed=sum((run(block(i,(k,),j),s,b0,v0)<<k) for k in range(m))
        assert disclosed==s
        for _ in range(3):
            b=rnd.randrange(1,1<<m);v=rnd.randrange(1,1<<m)
            actual=answer(receipt[s],b,v)
            assert actual==run(word,s,b,v)
            for mutated in sorted(grow([s],m,2)):
                y=answer(receipt[mutated],b,v)
                assert y==run(word,mutated,b,v)
                new_credit+=(actual!=y)
                tested+=1
        one+=1
        if trial==0:first=[i,j,len(cell),len(envelope),len(word),len(hits)]
    tab=[]
    poly=[1]
    for n in range(1,25):
        a=[0]*(len(poly)+6)
        for l,r in enumerate(poly):
            for z,w in enumerate([8,21,35,35,21,7,1]):a[l+z]+=r*w
        poly=a
        R=sum(poly[:n+1]);lower=8**n*sum(comb(4*n,j) for j in range(n+1))
        if n in [1,2,3,4,6,8,12,16,24]:
            tab.append(dict(m=7*n,b=4*n,h=n,survivors=8**n,localized=R,ordinary=lower,ratio=lower/R))
    return dict(block_scripts=script,calibration_pairs_per_14_role_world=14*14,synthetic_worlds=one,
        counterfactual_tests=tested,nonzero_credit=new_credit,first=first,resource=tab)

if __name__=='__main__':
    data=check();print(data)
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
