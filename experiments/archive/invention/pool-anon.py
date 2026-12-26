"""Anonymous local alphabets. Standard-library simulation, one joint action per job.
Ranks, values and coordinate frames are private to the test harness.
"""
from itertools import product
from pathlib import Path
from random import Random
from collections import Counter
import json

p,n,M,L=5,8,1280,128
def dot(w,x):return sum(a*b for a,b in zip(w,x))%p
def apply(A,x):return tuple(dot(w,x) for w in A)
def difference(v,u):return tuple((a-b)%p for a,b in zip(v,u))
def inverse(P):return {y:x for x,y in P.items()}
def compose(P,Q):return {x:P[y] for x,y in Q.items()}
def cycle(P,o):
    C={}
    for i in range(p):
        if o in C:return None
        C[o]=i;o=P[o]
    return C if C.get(o)==0 else None
def linearize(C,P):
    a=inverse(C);v=C[P[a[0]]];s=(C[P[a[1]]]-v)%p
    if s not in (1,p-1) or any(C[P[x]]!=(s*y+v)%p for x,y in C.items()):return None
    return s,v
def infer(alphabet,updates):
    for u in updates:
        for v in [None]+updates:
            t=u if v is None else compose(compose(u,v),inverse(compose(v,u)))
            C=cycle(t,alphabet[-1])
            if C and all(linearize(C,P) for P in updates):return C
    return None

def gauge(menus,updates,query):
    # These two constructions share only the old service and alphabet lists.
    origin=[a[0] for a in menus]
    def section(i,v,k=None,w=None):
        x=origin[:];x[i]=v
        if k is not None:x[k]=w
        return query(x)
    slices=[{v:section(i,v) for v in a} for i,a in enumerate(menus)]
    Pi={d:section(0,menus[0][1],1,v) for v,d in slices[1].items()}
    value=cycle(Pi,slices[0][origin[0]])
    assert value
    C=[compose(value,f) for f in slices]
    D=[infer(a,U) for a,U in zip(menus,updates)]
    assert all(D)
    frames=[]
    for Q in [C,D]:
        coefs=[];offset=0
        for F,f,a in zip(Q,slices,menus):
            g=compose(value,f);w=(g[a[1]]*pow((F[a[1]]-F[a[0]])%p,-1,p))%p
            assert all(g[x]==(w*(F[x]-F[a[0]]))%p for x in a)
            coefs.append(w);offset+=w*F[a[0]]
        table=[[linearize(f,u) for u in U] for f,U in zip(Q,updates)]
        assert all(all(z) for z in table)
        frames.append((Q,tuple(coefs),{k:(v+offset)%p for k,v in value.items()},table))
    return frames

def reduced(A,ext=None):
    w=len(A[0]) if A else n
    a=[list(r)+([ext[i]] if ext is not None else []) for i,r in enumerate(A)]
    J=[]
    for c in range(w):
        k=len(J);i=next((i for i in range(k,len(a)) if a[i][c]),None)
        if i is None:continue
        J.append(c);a[k],a[i]=a[i],a[k]
        a[k]=[(v*pow(a[k][c],-1,p))%p for v in a[k]]
        for j,r in enumerate(a):
            if j!=k and r[c]:a[j]=[(u-v*r[c])%p for u,v in zip(r,a[k])]
    return J,a[:len(J)]
def orthogonal(A):
    J,R=reduced(A);out=[]
    for h in range(n):
        if h in J:continue
        w=[int(i==h) for i in range(n)]
        for j,r in zip(J,R):w[j]=(-r[h])%p
        out.append(tuple(w))
    return out
def solve(A,z):
    J,R=reduced(A,z)
    assert len(J)==len(A)==len(A[0])
    return [r[-1] for r in R]
class Discover:
    def __init__(self):
        self.D=[];self.seen={};self.labels=set()
    def observe(self,x,d,hit):
        self.labels.add(d)
        if not hit:return
        if d in self.seen:self.D=reduced(self.D+[difference(x,self.seen[d])])[1]
        else:self.seen[d]=x
    def result(self):
        dim=n-len(self.D)
        if len(self.seen)!=p**dim or len(self.labels)!=len(self.seen):return None
        B=orthogonal(self.D)
        tags={k:apply(B,v) for k,v in self.seen.items()}
        return (B,tags) if len(set(tags.values()))==len(tags) else None

def episode(frame,menus,world_tape,seed,code):
    # Task-local memory. The tape is a rereadable list of independent menu
    # symbols. The final element of the stream is the late target pair.
    C,a,old,tbl=frame
    A=[a]+(code[0] if code else [])
    J,_=reduced(A);r=len(J)
    assert r==len(A)
    q=next(i for i in range(n-r+1) if (2*p)**r*p**(n-r-i)<=M)
    free=[i for i in range(n) if i not in J];locked=free[:q]
    actions={i:seed[i] for i in locked}
    tracked={i:C[i][seed[i]] for i in free[q:]}
    orig={i:(1,0) for i in J}
    for i,h in world_tape:
        if i is None:break
        s,t=tbl[i][h]
        if i in orig:
            u,v=orig[i];orig[i]=(s*u%p,(s*v+t)%p)
        elif i in tracked:tracked[i]=(s*tracked[i]+t)%p
    z,d=h;rhs=(old[z],)+(code[1][d] if code else ())
    x=[0 if i in J else c[seed[i]] for i,c in enumerate(C)]
    v=solve([[w[i] for i in J] for w in A],difference(rhs,apply(A,x)))
    for i,u in zip(J,v):
        x[i]=u;s,t=orig[i];actions[i]=inverse(C[i])[(s*u+t)%p]
    for i,t in tracked.items():actions[i]=inverse(C[i])[t]
    return actions,tuple(x),q,(2*p)**r*p**len(tracked),locked

def tokens(r,count):
    v=['%024x'%r.getrandbits(96) for _ in range(count)];assert len(set(v))==count
    return v
def run(seed,dim):
    r=Random(seed);tape=Random(10591+seed);nuisance=Random(91423+seed)
    menus=[tokens(r,p) for i in range(n)]
    secret=[]
    for a in menus:
        v=list(range(p));r.shuffle(v);secret.append(dict(zip(a,v)))
    updates=[]
    for C in secret:
        updates.append([{x:inverse(C)[(u-y)%p] for x,y in C.items()} for u in r.sample(range(p),2)])
    def raw(x):return tuple(g[u] for g,u in zip(secret,x))
    a=tuple(r.randrange(1,p) for _ in menus)
    while True:
        B=[tuple(r.randrange(p) for _ in menus) for _ in range(dim)]
        if len(reduced([a]+B)[0])==dim+1:break
    old=tokens(r,p);new=dict(zip(product(range(p),repeat=dim),tokens(r,p**dim)))
    def target(x):return old[dot(a,raw(x))]
    frames=gauge(menus,updates,target)
    # Negative controls. A transposition cannot normalize a regular
    # prime cycle here and a genuinely curved class cannot pass the rank test.
    tr=dict(zip(menus[0],menus[0]));u,v=menus[0][:2];tr[u],tr[v]=v,u
    assert not infer(menus[0],updates[0]+[tr])
    curved=Discover()
    for a0,a1 in product(range(p),repeat=2):
        for j in range(2,n):
            v=[a0,a1]+[0]*(n-2);v[j]=1
            curved.observe(tuple(v),(a0*a0+a1)%p,True)
            v[j]=0;curved.observe(tuple(v),(a0*a0+a1)%p,True)
    assert not curved.result() and len(curved.D)==n
    agents=[Discover(),Discover()];codes=[None,None];counts=Counter();q_table={}
    for step in range(30000):
        mode='deploy' if codes[0] else 'discover'
        stream=[(nuisance.randrange(n),nuisance.randrange(2)) for _ in range(L)]
        seed_tokens=[tape.choice(a) for a in menus]
        z=r.choice(old);d=r.choice(list(new.values()))
        outs=[episode(f,menus,iter(stream+[(None,(z,d))]),seed_tokens,c) for f,c in zip(frames,codes)]
        physical,_,q,cost,frozen=outs[0]
        assert physical==outs[1][0] and frozen==outs[1][4]
        actual=[physical[i] for i in range(n)]
        for i,k in reversed(stream):
            if i not in frozen:actual[i]=inverse(updates[i][k])[actual[i]]
        assert target(actual)==z
        hit=(new[apply(B,raw(actual))]==d)
        for f,o,h in zip(frames,outs,agents):
            assert o[1]==tuple(a[v] for a,v in zip(f[0],actual))
            if mode=='discover':h.observe(o[1],d,hit)
        counts[mode]+=1;counts[mode+'_success']+=int(hit)
        q_table[mode]=(q,cost)
        if mode=='deploy':
            assert hit
            if counts[mode]==128:break
        elif hit:
            codes=[h.result() for h in agents]
            assert bool(codes[0])==bool(codes[1])
            if codes[0]:assert len(codes[0][0])==dim
    assert counts['deploy']==128
    return dict(seed=seed,rank=dim,counts=dict(counts),early_and_states=q_table,
        learned=dict(rows=codes[0][0],decoding=codes[0][1]),permutation_rejected=True,curved_rejected=True)
if __name__=='__main__':
    data=[run(88100+i+d*20,d) for d in (1,2) for i in range(8)]
    summary={}
    for j in (1,2):
        rows=[v for v in data if v['rank']==j]
        summary[j]=dict(total=dict(sum((Counter(u['counts']) for u in rows),Counter())),
                        jobs_to_discover=[u['counts']['discover'] for u in rows],
                        early_and_states=rows[0]['early_and_states'])
    print(summary)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=summary,events=L,runs=data),indent=2),encoding='utf8')
