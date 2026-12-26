"""Finite-state replay under post-hoc upgrades. No external data."""
from collections import deque
from itertools import product
from pathlib import Path
from math import comb, perm
from random import Random
import json

def count(m,n=None):
    if n==0:return 1
    ans=int(n is None)
    for k in range(1,m+1):
        q=k*(k+1)//2
        ways=(1<<q) if n is None else sum(comb(q,v) for v in range((n-k)%2,min(q,n-k)+1,2))
        ans+=perm(m,k)*ways
    return ans

def append(st,a):
    parity,rows=st
    return (parity^(1<<a),tuple((j,b^(1<<a)) for j,b in rows if j!=a)+((a,0),))

def one(m):
    # Simultaneous truth tables for all 4^m programs from initial zero.
    programs=list(product(range(4),repeat=m))
    masks=[[sum(1<<i for i,p in enumerate(programs) if p[a]==j)
            for j in range(4)] for a in range(m)]
    def nxt(f,a):
        keep,flip,_,set1=masks[a]
        return (f&keep)|((~f)&flip)|set1
    start=(0,())
    states={start:0};fr=deque([start])
    while fr:
        z=fr.popleft()
        for a in range(m):
            r=append(z,a);v=nxt(states[z],a)
            if r not in states:
                states[r]=v;fr.append(r)
            assert states[r]==v
    assert len(states)==len(set(states.values()))==count(m)
    L=m*(m+3)//2
    exact={0};ns=[]
    for n in range(L+2):
        assert len(exact)==count(m,n)
        ns.append(len(exact))
        exact={nxt(f,a) for f in exact for a in range(m)}
    return dict(m=m,states=len(states),bits=(len(states)-1).bit_length(),by_length=ns)

def rank(vectors):
    piv={}
    for z in vectors:
        while z:
            k=z.bit_length()-1
            if k in piv:z^=piv[k]
            else:piv[k]=z;break
    return len(piv)

def runsegment(word,s,b,v):
    x=y=0
    for a in word:
        y^=x*((v>>a)&1)
        x=(x*((s>>a)&1))^((b>>a)&1)
    return y

def two(m):
    # Each gadget is executed as two separate segments with x reset to zero.
    # Only the bias b at the inserted letter can affect its paired difference.
    cols=[]
    R=1<<m
    for a,c,T in product(range(m),range(m),range(R)):
        w=[j for j in range(m) if (T>>j)&1]+[c]
        col=0
        for v,s in product(range(m),range(R)):
            val=runsegment([a]+w,s,1<<a,1<<v)^runsegment(w,s,1<<a,1<<v)
            col|=val<<((a*m+v)*R+s)
        cols.append(col)
    n=m*m*R
    assert rank(cols)==n
    sub=[]
    for k in range(m+1):
        mask=sum(1<<(i*R+s) for i in range(m*m) for s in range(1<<(m-k)))
        got=rank(v&mask for v in cols)
        assert got==n>>k
        sub.append(got)
    return dict(m=m,independent=n,rank_after_prefix_hints=sub,
                fixed_length=(m+5)*n,initial_reveal_only=m*R)

def independent(rows):
    piv={};ans=[]
    for a,z,f in reversed(rows):
        v=z
        while v:
            j=v.bit_length()-1
            if j in piv:v^=piv[j]
            else:piv[j]=v;ans.append((a,z,f));break
    return ans

def summarize(word,m,s):
    # Pre-bit is dot(x,b); augment x by a constant coordinate.
    x=0;tot=[0]*m;rows=[]
    for a in word:
        aug=x|(1<<m)
        tot[a]^=aug
        rows.append((a,aug,tuple(tot)))
        x=(x if (s>>a)&1 else 0)^(1<<a)
    # Retain independent rows per letter from the right, then restore order.
    ix={id(row[2]):i for i,row in enumerate(rows)}
    chosen=sum([independent([r for r in rows if r[0]==a]) for a in range(m)],[])
    return x,tot,sorted(chosen,key=lambda r:ix[id(r[2])])

def invoke(archive,m,b,prog,init):
    x,tot,rows=archive
    def dot(v,w):return (v&w).bit_count()%2
    pre=[0]*m;y=init
    for a,z,t in reversed(rows):
        op=prog[a][dot(z,b)]
        if op>=2:pre=t;y=op-2;break
    for a in range(m):
        both=tot[a]^pre[a];high=dot(both,b)
        low=high^((both>>m)&1)
        y^=(low*(prog[a][0]==1))^(high*(prog[a][1]==1))
    return dot(x,b),y

def verify():
    rng=Random(1234);cases=0
    for m in range(1,7):
        for _ in range(20):
            word=[rng.randrange(m) for _ in range(rng.randrange(1,100))]
            s=rng.randrange(1<<m)
            data=summarize(word,m,s)
            assert len(data[2])<=m*(m+1)
            for _ in range(40):
                b=rng.randrange(1<<m)
                prog=[[rng.randrange(4),rng.randrange(4)] for _ in range(m)]
                init=rng.randrange(2);x=0;y=init
                for a in word:
                    q=prog[a][x];y=(y^q) if q<2 else q-2
                    x=((x if (s>>a)&1 else 0)^((b>>a)&1))
                assert invoke(data,m,b,prog,init)==(x,y)
                cases+=1
    return cases

if __name__=='__main__':
    data=dict(one=[one(m) for m in range(1,5)],two=[two(m) for m in range(1,6)],
              arbitrary_second_trials=verify())
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    print(data)
