"""Exact small design problems for adaptive directed binary reads.
R[t-1] is a bit mask of source ports for read t; port 0 always fair.
"""
from itertools import product
from functools import reduce
from operator import xor
from pathlib import Path
from fractions import Fraction
import json
import numpy as np
from scipy.optimize import linprog

def multiply(u, mask):
    return np.prod([u[i] for i in range(len(u)) if mask>>i & 1],axis=0) if mask else 1

def restrictions(R):
    out=set()
    # History port 0 is always fair and independent in the realization.
    for t,s in enumerate(R,1):
        assert 0<s<1<<t
        for a in range(1,1<<(t-1)):
            z=reduce(xor,[m for j,m in enumerate(R) if a>>j & 1],s)
            if (z & (2*a))==2*a:
                out.add(a | 1<<(t-1))
    return out

def solve(d,F):
    rows=np.array(list(product([-1,1],repeat=d)),float).T
    eqs=np.array([np.ones(1<<d)]+[multiply(rows,m) for m in sorted(F)])
    out=linprog(np.r_[np.zeros(1<<d),-1],A_eq=np.c_[eqs,np.zeros(len(eqs))],b_eq=np.r_[1,np.zeros(len(F))],
      A_ub=np.c_[-rows,np.ones(d)],b_ub=np.zeros(d),method='highs')
    assert out.success
    prob=out.x[:-1]
    return -out.fun,{''.join('+' if x==1 else '-' for x in u):str(Fraction(float(v)).limit_denominator(10**5))
                     for u,v in zip(rows.T,prob) if v>1e-9}

def witnesses(rows,probs,F):
    M=probs*np.array([multiply(rows,m) for m in sorted(F)]).reshape(len(F),-1) if F else None
    out=linprog(-probs,A_eq=M,b_eq=np.zeros(len(F)) if F else None,bounds=[(-1,1)]*len(probs),method='highs')
    assert out.success
    return -out.fun,out.x

def unpack(prob):
    return (np.array([[1 if v=='+' else -1 for v in u] for u in prob]).T,
            np.array([float(Fraction(z)) for z in prob.values()]))

def ext(R,s):
    return {m^(1<<len(R)) for m in restrictions(R+[s]) if m>>len(R)}

def design(R,choices,alpha):
    """Choose one previous law, support ALL proposed future reads simultaneously."""
    d=len(R); M=1<<d
    rows=np.array(list(product([-1,1],repeat=d)),float).T
    size=(1+len(choices))*M+1
    def vec(k,v):
        z=np.zeros(size);z[k*M:(k+1)*M]=v
        return z
    eq=[vec(0,np.ones(M))]+[vec(0,multiply(rows,m)) for m in sorted(restrictions(R))]+[vec(0,z) for z in rows]
    rhs=[1]+[0]*len(restrictions(R))+list(alpha)
    ub=[]
    for i,s in enumerate(choices,1):
        for f in sorted(ext(R,s)):
            eq.append(vec(i,multiply(rows,f)));rhs.append(0)
        for e in np.eye(M):
            ub.extend([vec(i,e)-vec(0,e),-vec(i,e)-vec(0,e)])
        u=vec(i,-np.ones(M));u[-1]=1;ub.append(u)
    obj=np.zeros(size);obj[-1]=-1
    res=linprog(obj,A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=np.zeros(len(ub)),bounds=[(0,1)]*M+[(-1,1)]*(size-1-M)+[(0,1)],method='highs')
    assert res.success
    keep=res.x[:M]>1e-8
    return -res.fun,rows[:,keep].astype(int),res.x[:M][keep]