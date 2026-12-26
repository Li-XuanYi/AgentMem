"""Read-only anonymous task experiments. No latent identity in the learner.
A query is a conjunction of same-start word comparisons, reduced to one bit.
The exact oracle below is for finite-population verification, not noisy learning.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from dataclasses import dataclass
from collections import deque
from functools import lru_cache
from itertools import combinations,product
import numpy as np

@dataclass(frozen=True)
class Machine:
    trans:tuple
    def __call__(self,w):
        i=0
        for b in w:i=self.trans[i][b]
        return i

def evalbit(machine,term):
    u,v,match=term
    return (machine(u)==machine(v))==match

def holds(machine,q):
    return int(all(evalbit(machine,e) for e in q))

def width(q):
    return len({w for u,v,_ in q for w in (u,v)})

def population(machines,mass=None):
    # Return a function mapping each query to its aggregate only.
    if mass is None:mass=np.ones(len(machines),dtype=int)
    def moment(q):
        return sum(m*holds(a,q) for m,a in zip(mass,machines))
    return moment

def diagnose(A,condition,count):
    # Learn transitions on demand. A mixed answer creates a new predicate.
    reps=[()]
    cert=[]
    table=[]
    i=0
    while i<len(reps):
        row=[]
        for a in range(A):
            word=reps[i]+(a,)
            for j,r in enumerate(reps):
                test=(word,r,True)
                part=count(condition+(test,))
                if 0<part<count(condition):
                    return None,test,()
                yes=(part>0)
                cert.append((word,r,yes))
                if yes:break
            else:
                j=len(reps);reps.append(word)
            row.append(j)
        table.append(tuple(row));i+=1
    return Machine(tuple(table)),None,tuple(cert)

class Compiler:
    def __init__(self,A,oracle):
        self.mass=[]; self.types=[]; self.cert=[]; self.questions=[]
        self.log={}; self.born=[]
        def count(q):
            if q not in self.log:self.log[q]=oracle(q)
            out=self.log[q]-sum(n*holds(t,q) for n,t in zip(self.mass,self.types))
            assert out>=0
            return out
        # Unary nodes are removed as soon as their sibling was exhausted.
        tree=None
        def frontier(t,q=(),addr=()):
            if t is None:return [(q,addr)]
            u,v,_=t[0]
            return frontier(t[1],q+((u,v,False),),addr+(1,))+frontier(t[2],q+((u,v,True),),addr+(2,))
        def update(t,addr,value):
            if not addr:return value
            i=addr[0];t[i]=update(t[i],addr[1:],value)
            if t[i]=='dead':return t[3-i]
            return t
        assert count(())>0
        while tree!='dead':
            q,addr=min(frontier(tree),key=lambda item:len(item[0]))
            assert count(q)>0
            t,e,cert=diagnose(A,q,count)
            if t is None:
                tree=update(tree,addr,[e,None,None])
                self.born.append((q,e))
                continue
            self.questions.append(q)
            self.mass.append(count(q));self.types.append(t);self.cert.append(cert)
            tree=update(tree,addr,'dead')
        self.n=len(self.types)
        self.Q=np.array([[holds(t,q) for t in self.types] for q in self.questions])
        assert np.all(np.triu(self.Q)==np.eye(self.n))
        # Invert a unit lower triangular integer matrix without rounding.
        self.U=np.eye(self.n,dtype=object)
        for i in range(self.n):
            for j in range(i):
                if self.Q[i,j]:self.U[i]-=self.U[j]
        assert np.array_equal(self.Q@self.U,np.eye(self.n))
        assert self.questions[-1]==()
        self.b=self.n.bit_length()-1
        assert max(map(width,self.log))<=2*(self.b+1)
        assert max(map(width,self.questions))<=2*self.b

    def operator(self,target):
        """Return the executable signed experiment for any new type-level rule."""
        return np.asarray(target)@np.asarray(self.U,float)

    def residuals(self,oracle):
        # A separate one-bit query per product. Never pool more than b+1 tests.
        out=[];cache={}
        def ask(q):
            if q not in cache:cache[q]=oracle(q)
            return cache[q]
        for i,proof in enumerate(self.cert):
            for u,v,yes in proof:
                mismatch=(u,v,not yes)
                value=sum(int(a)*ask(q+(mismatch,)) for a,q in zip(self.U[i],self.questions) if a)
                out.append((value,i,mismatch))
        assert max(map(width,cache),default=0)<=2*(self.b+1)
        return out,cache

def separate(k,A=2,seed=10,maxstates=6):
    rng=np.random.default_rng(seed)
    out=[];seen=set()
    while len(out)<k:
        m=rng.integers(2,maxstates+1)
        table=tuple(tuple(row) for row in rng.integers(0,m,size=(m,A)).tolist())
        t=Machine(table)
        canonical=diagnose(A,(),population([t]))[0]
        if canonical not in seen:
            out.append(t);seen.add(canonical)
    return out

def bits(xs):
    # Each anonymous pair can coalesce, never with a different pair.
    loc=1;row=[]
    for v in xs:
        row.extend([loc,loc+1-v]);loc+=2-v
    return Machine((tuple(row),)+tuple((i,)*len(row) for i in range(1,loc)))

def odd_even(d):
    seq=list(product([0,1],repeat=d))
    return [[bits(x) for x in seq if sum(x)%2==i] for i in (0,1)]
