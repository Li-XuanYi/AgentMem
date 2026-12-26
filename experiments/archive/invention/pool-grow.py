"""Autonomous formation and reuse of joint controls. Controlled finite simulator.
Only the external driver knows the acceptance rule. No copy of a live task.
"""
from itertools import product
from pathlib import Path
from collections import Counter
import random,math,json

def dot(a,x,p):return sum(e*f for e,f in zip(a,x))%p
def act(A,x,p):return tuple(dot(a,x,p) for a in A)
def plus(x,y,p):return tuple((a+b)%p for a,b in zip(x,y))
def scale(a,v,p):return tuple((a*x)%p for x in v)
def combine(C,x,n,p):return tuple(sum(u*r[j] for u,r in zip(x,C))%p for j in range(n))
def draw(r,n,p):return tuple(r.randrange(p) for _ in range(n))
def basis(m):return [tuple(int(i==j) for i in range(m)) for j in range(m)]

class Frame:
    def __init__(self,A,n,p):
        self.A=A;self.n=n;self.p=p;self.r=len(A)
        rows=[list(a)+list(e) for a,e in zip(A,basis(self.r))]
        cols=[]
        for j in range(n):
            k=len(cols)
            h=next((i for i in range(k,self.r) if rows[i][j]),None)
            if h is None:continue
            rows[k],rows[h]=rows[h],rows[k]
            rows[k]=list(scale(pow(rows[k][j],-1,p),rows[k],p))
            for i in range(self.r):
                if i!=k:rows[i]=list(plus(rows[i],scale(-rows[i][j],rows[k],p),p))
            cols.append(j)
        self.rank=len(cols);self.J=cols
        self.free=[i for i in range(n) if i not in cols]
        self.trans=[r[n:] for r in rows]
        self.red=[r[:n] for r in rows]
    def choose(self,z,u):
        assert self.rank==self.r and len(z)==self.r and len(u)==len(self.free)
        x=[0]*self.n
        for i,j in enumerate(self.free):x[j]=u[i]
        for h,k in enumerate(self.J):
            x[k]=(dot(self.trans[h],z,self.p)-dot(self.red[h],x,self.p))%self.p
        return tuple(x)
    def tangent(self):
        return [self.choose((0,)*self.r,e) for e in basis(len(self.free))]
    def extend(self,w):
        z=[0]*self.n
        for i,k in enumerate(self.free):z[k]=w[i]
        return tuple(z)
    def inside(self,v):
        return all(dot(v,t,self.p)==0 for t in self.tangent())

def discover(F,ask,pilots,pad=0):
    # A new physical batch is used for each ask. 'ask' accepts only an
    # earlier free vector and the index of a fixed external test condition.
    p=F.p;m=len(F.free);Q={};assigned=[];points=[];cache={}
    def sig(v):
        if v not in cache:cache[v]=tuple(ask(v,k) for k in range(pilots))
        return cache[v]
    Q[sig((0,)*m)]=()
    for e in basis(m):
        a=sig(e)
        if a not in Q:
            points.append(e)
            assigned=[r+(0,) for r in assigned]
            Q={}
            for h in product(range(p),repeat=len(points)):
                z=combine(points,h,m,p)
                if sig(z) in Q:raise ValueError('conflicting finite signatures')
                Q[sig(z)]=h
        assigned.append(Q[a])
    return [F.extend(w) for w in zip(*assigned)],len(cache)

def run_stream(F,target,r,steps):
    # Stateless driver generates a fresh interleaving. 't' belongs to
    # the verifier only. The writer keeps M = s and the short column z.
    n,p=F.n,F.p
    s=[1]*n;z=[0]*F.r
    t=[0]*n;oracle=[1]*n
    for _ in range(steps):
        i=r.randrange(n);a=1 if r.randrange(2) else -1;k=r.randrange(p)
        oracle[i]*=a;t[i]=(a*t[i]+k)%p
        s[i]*=a
        for j,w in enumerate(F.A):z[j]=(z[j]+w[i]*s[i]*k)%p
    # Request arrives only now. Solve A diag(s) y = target + z.
    goal=target()
    u=F.choose(plus(goal,z,p),draw(r,n-F.r,p))
    y=tuple(a*b%p for a,b in zip(s,u))
    # A separate checker pulls the physical response back to early addresses.
    actual=tuple(a*(b-c)%p for a,b,c in zip(oracle,y,t))
    assert act(F.A,actual,p)==goal
    return actual

def build(seed,steps):
    rr=random.Random(seed);n=14;p=7
    # The evaluator changes its condition without announcing any coefficients.
    # At two change points a past direction returns in a different combination.
    hidden=[]
    for q in range(5):
        while True:
            v=draw(rr,n,p)
            if not Frame(hidden,n,p).inside(v):break
        hidden.append(v)
    series=hidden[:2]+[plus(hidden[0],scale(3,hidden[1],p),p)]+hidden[2:]+[hidden[1]]
    A=[];labels=[];rows=[];fail=0
    for idx,latent in enumerate(series):
        F=Frame(A,n,p)
        # Service evaluates an opaque target slot. Every observation is one bit.
        def reward(x,d):return int(dot(latent,x,p)==d)
        # Independent validation stream. The late challenge exposes a deviation
        # from a service that should be able to meet any supported requirement.
        pilot_misses=0
        for _ in range(12):
            z=draw(rr,F.r,p);d=rr.randrange(p)
            x=run_stream(F,lambda:z,rr,steps//8)
            pilot_misses+=1-reward(x,d)
        # Disagreement triggers an audit. The same old constraints are kept in
        # each fresh experiment. Matched conditions are sampled with replacement.
        if not pilot_misses:raise ValueError('unexpected absence of a trigger')
        base=[(draw(rr,F.r,p),draw(rr,n-F.r,p),rr.randrange(p)) for _ in range(52)]
        calls=0;new=[];points=0
        def ask(v,k):
            nonlocal calls
            calls+=1
            z,w,d=base[k]
            early=plus(w,v,p)
            x=F.choose(z,early)
            assert act(F.A,x,p)==z
            return reward(x,d)
        try:new,points=discover(F,ask,len(base))
        except ValueError:
            fail+=1;raise
        if new:
            A=A+new
        live=Frame(A,n,p)
        # Semantic alignment of a new anonymous service with the generated
        # controls. A single scalar target has a known finite ordering, but
        # the functional on the original input is private. Do not identify
        # it from a physical slot label. Each comparison is a fresh task.
        def read(t):
            nonlocal calls
            vals=[]
            for d in range(p):
                x=live.choose(t,draw(rr,len(live.free),p))
                vals.append(reward(x,d));calls+=1
            if sum(vals)!=1:return None
            return vals.index(1)
        w=tuple(read(t) for t in basis(live.r))
        if None in w:raise ValueError('reject inconsistent new rule')
        # Confirm on fresh trials not used to fit either mapping.
        for _ in range(32):
            t=draw(rr,live.r,p);x=live.choose(t,draw(rr,len(live.free),p))
            calls+=1
            if not reward(x,dot(w,t,p)):raise ValueError('reject unstable transfer')
        assert combine(A,w,n,p)==latent
        directions=Frame(A,n,p);labels=[l+(0,)*len(new) for l in labels]+[w]
        # In a return task only compatible joint requests are made. Test an
        # independent target as well, with explicit rejection of conflict.
        fixed=success=early_ok=0;denied=0
        for it in range(32):
            goal=draw(rr,live.r,p);z=goal[:F.r];d=dot(w,goal,p)
            if not new:
                assert d==dot(w,z,p)
                denied+=int(dot(w,z,p)!=(d+1)%p)
            # The actor only receives old z and the requested new d.
            def terminal():
                if not new:return z
                assert len(new)==1
                val=(d-dot(w[:F.r],z,p))*pow(w[-1],-1,p)%p
                return z+(val,)
            physical=run_stream(live,terminal,rr,steps)
            assert act(F.A,physical,p)==z
            assert all(dot(L,terminal(),p)==dot(a,physical,p) for L,a in zip(labels,series))
            success+=reward(physical,d)
            fixed+=reward(run_stream(F,lambda:z,rr,steps),d)
            early_ok+=int(act(F.A,physical,p)==z)
        rows.append(dict(episode=idx,before=F.r,after=live.r,monitor_bits=math.ceil(n+live.r*math.log2(p)),
            independent_full_bits=math.ceil(n*math.log2(2*p)),observed_misses=pilot_misses,
            free_directions=F.tangent(),birth=new,semantic_code=w,calibration_and_confirmation=calls,
            proposals=points,accepted=success,frozen=fixed,old_preserved=early_ok,rejected_incompatible=denied))
    return rows

if __name__=='__main__':
    blocks=[build(73020+i,4096) for i in range(8)]
    groups={}
    for label,new in [('birth',True),('reuse',False)]:
        B=[r for batch in blocks for r in batch if bool(r['birth'])==new]
        groups[label]={'periods':len(B),'trials':len(B)*32}
        for k in ['accepted','frozen','old_preserved','rejected_incompatible','calibration_and_confirmation']:
            groups[label][k]=sum(r[k] for r in B)
    print(groups)
    print([(x['before'],x['after'],x['calibration_and_confirmation']) for x in blocks[0]])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(groups=groups,horizon=4096,seeds=blocks),indent=1),encoding='utf8')
