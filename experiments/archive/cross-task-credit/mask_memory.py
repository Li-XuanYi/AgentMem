"""One-pass posterior credit for a finite scale grid. No past edits are retained.
Random(seed) emulates the replayable public random tape in the analysis.
For clarity the learner uses an exact integer urn and double precision decoding.
"""
from math import log, exp, inf
from functools import lru_cache
from random import Random
import numpy as np
from scipy.special import betaln, logsumexp
import json


@lru_cache(maxsize=1024)
def log_mass(grid,t,k):
    return logsumexp([betaln(c-.5+k,.5+t-k)-betaln(c-.5,.5) for c in grid])-log(len(grid))


@lru_cache(maxsize=2048)
def weight(grid,t,k,s,alpha):
    if s<0 or s>=t:
        return 0.
    if alpha==inf:
        if s<t-1:
            return 0.
        z=0
    else:
        z=log(alpha)+betaln(alpha+s,t-s)
    return exp(z-log_mass(grid,t,k))


class MaskMemory:
    def __init__(self,initial,seed,grid,dim=0):
        self.state=initial
        self.seed=seed
        self.rng=Random(seed)
        self.grid=tuple(grid)
        self.c=self.rng.choice(self.grid)
        self.t=self.k=0
        self.score=np.zeros(dim) if dim else None

    def add(self,edit):
        selected=self.rng.randrange(2*(self.c+self.t)) < 2*(self.c+self.k)-1
        self.t+=1
        if selected:
            self.k+=1
            if self.score is None:
                self.state=edit(self.state)
            else:
                self.state,z=edit(self.state)
                self.score+=z
        return selected

    def snapshot(self,read):
        return (self.seed,self.grid,self.t,self.k,read(self.state),
                self.score.copy() if self.score is not None else None)

    @staticmethod
    def credits(ticket,alpha,reward):
        seed,grid,t,k,result,_=ticket
        y=reward(result)
        opened=y*weight(grid,t,k,k-1,alpha)
        closed=-y*weight(grid,t,k,k,alpha)
        # Iterate over opportunity IDs, not original data.
        rng=Random(seed)
        c=rng.choice(grid)
        seen=0
        for j in range(t):
            b=rng.randrange(2*(c+j))<2*(c+seen)-1
            seen+=b
            yield opened if b else closed
        assert seen==k

    @staticmethod
    def gradient(ticket,alpha,reward):
        seed,grid,t,k,result,z=ticket
        return reward(result)*weight(grid,t,k,k-1,alpha)*z


def check():
    from itertools import product
    from law_check import read,posterior,mass,prob
    grid=(1,2,4,8)
    n=6
    alphas=(1.,2.,5.7,inf)
    errors=[]
    for a in alphas:
        for A in product((0,1),repeat=n):
            k=sum(A)
            y=read(A)
            x=np.array([(2*b-1)*y*weight(grid,n,k,k-b,a) for b in A])
            errors.append(float(max(abs(x-posterior(a,A,y,grid)))))
    # Proof by enumeration for a shared parameter and branch-dependent q.
    th=.33
    def utility(A,B,theta):
        value=0
        probability=1.
        tag=0.
        for i,(m,b) in enumerate(zip(A,B)):
            if m:
                x=(-1 if value==1 else 1)*(1+.1*i)
                q=1/(1+exp(-theta*x))
                tag+=(b-q)*x
                probability*=q if b else 1-q
                if b:
                    value=(value+1+i%2)%3
            elif b:
                return 0.,0.,0.
        return (.1,-1.,.4)[value],probability,tag

    graderr=[]
    for a in alphas:
        grad=0.
        fd=0.
        h=1e-5
        for A in product((0,1),repeat=4):
            k=sum(A)
            if not k:
                continue
            for B in product((0,1),repeat=4):
                y,p,z=utility(A,B,th)
                if p==0.:
                    continue
                q=np.mean([mass(c,k,4) for c in grid])
                ticket=(0,grid,4,k,y,z)
                grad+=p*q*MaskMemory.gradient(ticket,a,float)
                vals=[utility(A,B,v) for v in (th+h,th-h)]
                fd+=prob(a,k-1,3)*(vals[0][0]*vals[0][1]-vals[1][0]*vals[1][1])/(2*h)
        graderr.append(float(abs(grad-fd)))
    delayed=0
    for seed in range(400):
        m=MaskMemory(0,seed,grid)
        tickets=[]
        for t in range(1,129):
            m.add(lambda s:1-s)
            if t in [2,11,53,128]:
                tickets.append(m.snapshot(int))
        for ticket in reversed(tickets):
            for a in alphas:
                result=list(m.credits(ticket,a,int))
                assert len(result)==ticket[2] and np.isfinite(result).all()
                delayed+=1
    assert max(errors)<1e-11 and max(graderr)<1e-8
    return {"max_coefficient_error":max(errors),"delayed_decodings":delayed,"gradient_errors":graderr}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
