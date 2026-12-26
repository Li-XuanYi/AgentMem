"""Offline, balanced binary audits. No production actions.
Finite-field arithmetic here only implements interpolation of a sparse change signal.
Test fixtures own the labels, ordering, delayed receipts, and full replay references.
The learner holds the old rules, small trinary aggregates and decoder workspace.
"""
from itertools import product,combinations
from math import log2,lgamma,log,ceil
from random import Random
import json

# Five base-three digits with t^5 = t^4-1. Positions 0..242 are available.
R=5
ORDER=3**R
def coeff(a):
    return [(a//(3**j))%3 for j in range(R)]
def number(row):
    return sum((v%3)*3**i for i,v in enumerate(row))
def add(a,b):
    return number([x+y for x,y in zip(coeff(a),coeff(b))])
def sub(a,b):
    return number([x-y for x,y in zip(coeff(a),coeff(b))])
def mul(a,b):
    if a<3:
        return number([a*x for x in coeff(b)])
    z=[0]*9
    for i,u in enumerate(coeff(a)):
        for j,v in enumerate(coeff(b)):
            z[i+j]+=u*v
    for j in range(8,4,-1):
        z[j-1]+=z[j]
        z[j-5]-=z[j]
    return number(z[:5])
def power(a,n):
    b=1
    while n:
        if n%2:
            b=mul(b,a)
        n//=2
        if n:
            a=mul(a,a)
    return b
def dot(a,b):
    out=0
    for u,v in zip(a,b):
        out=add(out,mul(u,v))
    return out


def solve(A,b):
    """Square system. A singular trial is skipped."""
    rows=[list(r)+[v] for r,v in zip(A,b)]
    n=len(rows)
    for i in range(n):
        j=next((j for j in range(i,n) if rows[j][i]),None)
        if j is None:
            return None
        rows[i],rows[j]=rows[j],rows[i]
        inv=power(rows[i][i],ORDER-2)
        rows[i]=[mul(x,inv) for x in rows[i]]
        for j,row in enumerate(rows):
            if i!=j and row[i]:
                rows[j]=[sub(x,mul(row[i],y)) for x,y in zip(row,rows[i])]
    return [r[-1] for r in rows]


def decode(registers,d,s):
    M=[number(registers[i*R:(i+1)*R]) for i in range(2*s)]
    if not any(M):
        return ()
    for h in range(s,0,-1):
        rec=solve([M[i:i+h] for i in range(h)],M[h:2*h])
        if rec is None:
            continue
        roots=[]
        for x in range(d):
            a=1
            for b in reversed(rec):
                a=sub(mul(a,x),b)
            if not a:
                roots.append(x)
        if len(roots)!=h:
            continue
        amp=solve([[power(x,i) for x in roots] for i in range(h)],M[:h])
        if amp!=[1 if i%2==0 else 2 for i in range(h)]:
            continue
        if all(dot(amp,[power(x,i) for x in roots])==m0 for i,m0 in enumerate(M)):
            return tuple(roots)
    return None


def moment_bit(x,d,r):
    if x==d:
        return 0
    return power(x,r//R)//(3**(r%R))%3


def code(x,d,r,j):
    a=(moment_bit(x,d,r)-moment_bit(x+1,d,r))%3
    return ((1,-1),(-1,-1),(1,1))[a][j]


def read(rules,x,q):
    return next(bits[q] for begin,bits in reversed(rules) if x>=begin)


def send(reg,r,x,q,j,coin,d,old,h=None):
    if h is None:
        h=code(x,d,r,j)
    reg[q][r]=(reg[q][r]-h)%3
    return coin*h*read(old,x,q)


def receive(reg,q,r,coin,result):
    reg[q][r]=(reg[q][r]+coin*(2*result-1))%3


def compile_patch(old,decoded):
    if any(cuts is None for cuts in decoded):
        return None
    boundaries=sorted(set([i for i,_ in old]+[j for cuts in decoded for j in cuts]))
    out=[]
    for x in boundaries:
        content=tuple(read(old,x,q)*(-1)**sum(u<=x for u in cuts)
                      for q,cuts in enumerate(decoded))
        if not out or out[-1][1]!=content:
            out.append((x,content))
    return out


def minimize(rules,d,k,fee=0):
    """Minimize wrong fields plus a fee per extra slot; uniform position weights."""
    n=len(rules)
    m=len(rules[0][1])
    ends=[i for i,_ in rules]+[d]
    def segment(i,j):
        v=[0]*m
        for a in range(i,j):
            for q in range(m):
                v[q]+=rules[a][1][q]*(ends[a+1]-ends[a])
        cost=sum((ends[j]-ends[i]-abs(x))//2 for x in v)
        return cost,tuple(1 if x>0 else -1 for x in v)
    dp={(0,0):(0,0)}
    for j in range(1,n+1):
        for u in range(1,min(j,k)+1):
            dp[j,u]=min((dp[i,u-1][0]+segment(i,j)[0]+fee*(u>1),i)
                         for i in range(u-1,j) if (i,u-1) in dp)
    best,slots=min((dp[n,u][0],u) for u in range(1,min(n,k)+1))
    ll=[]
    j=n
    for u in range(slots,0,-1):
        i=dp[j,u][1]
        ll.append((ends[i],segment(i,j)[1]))
        j=i
    return ll[::-1],best


def boundaries(v):
    return tuple(i for i,b in enumerate(v) if b!=(v[i-1] if i else 0))


def checker(proposal,truth):
    # Instrumented evaluator returns only the all-correct bit to the controller.
    # No detailed validation labels are available to the controller.
    return all(read(proposal,x,q)==v for x,row in enumerate(truth) for q,v in enumerate(row))


def run(truth,old,s,k,seed,noise=False,cache=None):
    """Independent test harness. cache is optional and only used to accelerate fixtures."""
    rng=Random(seed)
    d,m=len(truth),len(truth[0])
    assert d<=ORDER and len(old)<=k
    reg=[bytearray(2*s*R) for _ in range(m)]
    queue=[]
    for q,r,j in product(range(m),range(2*s*R),range(2)):
        order=list(range(d))
        rng.shuffle(order)
        for x in order:
            coin=rng.choice((-1,1))
            a=send(reg,r,x,q,j,coin,d,old,None if cache is None else cache[x,r,j])
            correct=int(a==truth[x][q])
            if noise and not queue:
                correct=1-correct
            queue.append((q,r,coin,correct))
    rng.shuffle(queue)
    for receipt in queue:
        receive(reg,*receipt)
    recovered=[decode(row,d,s) for row in reg]
    raw=compile_patch(old,recovered)
    # Ground truth comparisons here are diagnostics external to learner.
    truecuts=[boundaries([int(read(old,i,q)!=truth[i][q]) for i in range(d)])
              for q in range(m)]
    if not noise and max(map(len,truecuts))<=s:
        assert recovered==truecuts
    if raw is None or not checker(raw,truth):
        return old,dict(accepted=False,cuts=[len(v) for v in truecuts],sent=len(queue),
                        verify=d*m if raw is not None else 0)
    deployed,cost=minimize(raw,d,k)
    assert cost==sum(read(deployed,x,q)!=v for x,row in enumerate(truth) for q,v in enumerate(row))
    B={x for x,_ in old if x}
    D={x for x,_ in deployed if x}
    return deployed,dict(accepted=True,cuts=[len(v) for v in truecuts],
                         recovered_slots=len(raw),live=len(deployed),sent=len(queue),verify=d*m,
                         split=len(D-B),merge=len(B-D),dropped=len(raw)-len(deployed),wrong_fields=cost,
                         rules=deployed)


def verify():
    assert all(mul(x,power(x,ORDER-2))==1 for x in range(1,ORDER))
    d=10
    s=3
    cache={(x,r,j):code(x,d,r,j) for x,r,j in product(range(d),range(2*s*R),range(2))}
    counter=0
    old=[(0,(1,))]
    for size in range(s+1):
        for jumps in combinations(range(d),size):
            truth=[((-1)**sum(pos<=i for pos in jumps),) for i in range(d)]
            rules,row=run(truth,old,s,4,848+counter,cache=cache)
            assert row['accepted'] and checker(rules,truth)
            counter+=1
    noisy=run([(1,)]*d,old,s,4,156,True,cache)[1]
    overload=run([((-1)**i,) for i in range(d)],old,s,4,157,False,cache)[1]
    assert not noisy['accepted'] and not overload['accepted']
    return dict(nonzero_elements=242,all_signals=counter,single_error=noisy,overload=overload)


def experiment():
    from study import calendar,scenario
    import tzdata
    data=calendar(128)
    out={'checks':verify(),'tzdata':tzdata.__version__}
    for name,source,k,s in [('calendar',list(data.values()),12,4),
                            ('capped',list(data.values()),5,4),
                            ('edits',scenario(128,4),6,6)]:
        old=[(0,(-1,)*4)]
        rows=[]
        for i,t in enumerate(source):
            args=[tuple(int(a) for a in row) for row in t]
            old,row=run(args,old,s,k,405+i)
            if i+1<len(source):
                row['next_correct']=sum(int(read(old,j,q)==v) for j,x in enumerate(source[i+1]) for q,v in enumerate(x))
            rows.append(row)
        out[name]=rows
    d=128
    out['permutation_exact_log2']=lgamma(d+1)/log(2)
    return out

if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
