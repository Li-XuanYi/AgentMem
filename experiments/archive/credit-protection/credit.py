"""A receipts-only learner. NumPy batches are a test accelerator, not an in-flight log.
Every tag field is exogenous. No tag depends on the key, decision or current tree.
"""
import numpy as np
import math
from functools import lru_cache


def params(d,m,k,t):
    assert d>=2 and m>0 and d&(d-1)==m&(m-1)==t&(t-1)==0
    p=next(p for p in range(t+1,2*t+1) if all(p%v for v in range(2,math.isqrt(p)+1)))
    assert t*2*t>=m*k
    return d.bit_length(),p,4*t*t


def size(l,m):
    return m << max(0,l-1)


def sign(a):
    # parity for integers up to 32 bits, including arrays
    a=np.asarray(a,dtype=np.int64)
    for i in (16,8,4,2,1):
        a=a^(a>>i)
    return 1-2*(a&1)


def bit(l,w,z,m,t,p,hot):
    """Code entry by address. hot is the sorted tuple of protected parents for level l."""
    w,z=np.asarray(w,dtype=np.int64),np.asarray(z,dtype=np.int64)
    if size(l,m)<=4*t*t:
        return sign(w&z)
    v,u,b=w%t,(w//t)%(2*t),w//(2*t*t)
    a=z//t
    val=0
    base=1
    bound=(size(l,m)-1)//t
    while bound:
        val=(val+base*(a%p))%p
        base=(base*v)%p
        a=a//p
        bound//=p
    value=(1-2*b)*sign(u&val)*sign(v&(z%t))
    for j,node in enumerate(hot):
        value=np.where(z//m==node,sign(w&(j*m+z%m)),value)
    return value


def plan(leaves,L,mode):
    """Leaves use (depth, position, field scores). Record no previous scores."""
    levels=[set() for _ in range(L)]
    for depth,node,_ in leaves:
        for level in range(1,depth+1):
            levels[level].add(node>>(depth-level+1))
    if mode=='cold':
        return [()]*L
    if mode=='shift':
        return [tuple(sorted({(a+max(1,1<<(max(0,i-2))))%(1<<max(i-1,0))
                              for a in s})) for i,s in enumerate(levels)]
    return [tuple(sorted(s)) for s in levels]


def lookup(leaves,x,d):
    # field sums are integrated over the interval
    out=np.empty((len(x),len(leaves[0][2])))
    for h,j,a in leaves:
        out[(x>>(d.bit_length()-1-h))==j]=a*(1<<h)
    return out


def nonce(seed,n,L,width,gamma):
    """Equivalent independent fields of a pre-existing receipt ticket."""
    rng=np.random.default_rng(seed)
    return (rng.random(n)<2*gamma,rng.integers(L,size=n),
            rng.integers(width,size=n),2*rng.integers(2,size=n)-1)


def paths(x,q,l,d,m):
    if not l:
        return q,1
    key=x>>(d.bit_length()-1-l)
    return (key//2)*m+q,1-2*(key%2)


def issue(x,q,probs,tag,model,coins):
    d,m,t,p,gamma,hot=model
    measure,level,row,r=tag
    residual=(probs-gamma)/(1-2*gamma) if gamma<.5 else 0.
    actions=np.where(coins<residual,1,-1)
    for l,active in enumerate(hot):
        i=np.flatnonzero(measure & (level==l))
        z,s=paths(x[i],q[i],l,d,m)
        actions[i]=r[i]*s*bit(l,row[i],z,m,t,p,active)
    return actions


def settle(tag,Y,m,t,L):
    # Receiver has just the public random fields and scalar scores.
    measure,level,row,r=tag
    out=[]
    for l in range(L):
        ids=np.flatnonzero(measure & (level==l))
        width=min(size(l,m),4*t*t)
        values=np.bincount(row[ids]%width,weights=r[ids]*(2*Y[ids]-1),minlength=width)
        assert np.max(abs(values))<2**31 and np.all(values==np.rint(values))
        out.append(values.astype(np.int32))
    return out


def decode(table,model,n):
    # For exhaustive auditing use vectorization. Low-memory path is below.
    d,m,t,p,gamma,hot=model
    layers=[]
    for l,v in enumerate(table):
        matrix=bit(l,np.arange(len(v))[:,None],np.arange(size(l,m))[None,:],
                   m,t,p,hot[l])
        values=(v.astype(np.int64)@matrix)*(len(table)/(2*gamma*n))
        layers.append(values.reshape(-1,m))
    return layers


def stream_read(table,model,n):
    d,m,t,p,gamma,hot=model
    def read(l,j):
        v=table[l]
        return np.array([sum(int(val)*int(bit(l,w,j*m+q,m,t,p,hot[l]))
                            for w,val in enumerate(v)) for q in range(m)])*(len(table)/(2*gamma*n))
    return read


def optimize(d,m,k,read,leaves,prior,fee):
    """Depth first split DP. A frontier stores at most k triangular arrays of leaves."""
    def previous(h,j):
        mass=np.zeros(m)
        for a,b,score in leaves:
            if h>=a and j>>(h-a)==b:
                return prior*score/(1<<(h-a))
            if h<a and b>>(a-h)==j:
                mass+=score
        return prior*mass
    def visit(h,j,G,budget):
        adjusted=G+previous(h,j)
        scores={1:(float(np.maximum(0,adjusted).sum()),[(h,j,adjusted)])}
        if budget>1 and (1<<h)<d:
            delta=read(h+1,j)
            left=visit(h+1,2*j,(G+delta)/2,budget-1)
            right=visit(h+1,2*j+1,(G-delta)/2,budget-1)
            for a,(va,la) in left.items():
                for b,(vb,lb) in right.items():
                    if a+b>budget:
                        break
                    if a+b not in scores or va+vb-fee>scores[a+b][0]+1e-14:
                        scores[a+b]=(va+vb-fee,la+lb)
        return dict(sorted(scores.items()))
    options=visit(0,0,read(0,0),k)
    return max(options.values(),key=lambda pair:round(pair[0],12))[1]


def fast_optimize(G,leaves,k,prior,fee):
    """Test accelerator for a table of credit masses, equivalent to visit()."""
    d,m=G.shape
    F=G+prior*lookup(leaves,np.arange(d),d)/d
    decisions=[]
    for h in range(d.bit_length()-1,-1,-1):
        if (1<<h)==d:
            A=F
            vals=np.full((d,k+1),-np.inf)
            vals[:,1]=np.maximum(A,0).sum(1)
            decisions.append((A,None))
        else:
            A=A[::2]+A[1::2]
            comb=np.full((len(A),k+1),-np.inf)
            comb[:,1]=np.maximum(A,0).sum(1)
            route=np.zeros_like(comb,dtype=np.int16)
            for j in range(2,k+1):
                scores=vals[::2,1:j]+vals[1::2,j-1:0:-1]-fee
                route[:,j]=np.argmax(np.round(scores,13),axis=1)+1
                comb[:,j]=scores[np.arange(len(scores)),route[:,j]-1]
            vals=comb
            decisions.append((A,route))
    def recover(h,j,b):
        a,choice=decisions[-h-1]
        if b==1:
            return [(h,j,a[j].copy())]
        s=int(choice[j,b])
        return recover(h+1,2*j,s)+recover(h+1,2*j+1,b-s)
    return recover(0,0,int(np.argmax(np.round(vals[0],12))))


def expand(layers):
    state=layers[0]
    for z in layers[1:]:
        state=np.stack(((state+z)/2,(state-z)/2),axis=1).reshape(-1,state.shape[1])
    return state


def effects(x,q,delta,d,m):
    return (np.bincount(x*m+q,weights=delta,minlength=d*m)/len(x)).reshape(d,m)


def truth(G):
    root=[]
    while len(G)>1:
        root.append(G[::2]-G[1::2])
        G=G[::2]+G[1::2]
    return [G]+root[::-1]


def sign_policy(leaves,x,q,d):
    return np.where(lookup(leaves,x,d)[np.arange(len(x)),q]>0,1,-1)


def structure(leaves):
    return {(depth,j) for depth,j,_ in leaves}
