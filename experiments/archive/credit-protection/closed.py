"""Closed-batch variant. All checks are compiled before any feedback is released.
No input scan is allowed after release. The test harness alone sees the reference.
"""
from edits import (R,ORDER,add,mul,power,coeff,number,code,read,compile_patch,decode,receive,
                   boundaries,minimize,checker,send)
from random import Random
from itertools import product,combinations
from math import ceil,log2,factorial,log,lgamma
import json


def check_h(u,j):
    return ((1,-1),(-1,-1),(1,1))[u][j]


def certificate(cuts,points,d):
    # A verification function of the decoded patch, with no input or map lookup.
    out=[]
    for alpha in points:
        val=0
        term=1
        e=False
        for x in range(d):
            if x in cuts:
                e=not e
            if e:
                val=add(val,term)
            term=mul(term,alpha)
        out.extend(coeff(val))
    return bytearray(out)


def decide(reg,d,s,k,old,points):
    out=[]
    for receipt in reg:
        cuts=decode(receipt[:2*s*R],d,s)
        if cuts is None:
            return old,'reject-model',0
        if certificate(cuts,points,d)!=receipt[2*s*R:]:
            return old,'reject-check',0
        out.append(cuts)
    patch=compile_patch(old,out)
    return minimize(patch,d,k)[0],'ok',len(patch)


def cohort(truth,old,s,k,seed,jobs=16,noise=False,fixture=None,isolated=False):
    # Independent source holds its mapping only during issuance.
    # The non-adaptive, fixed audit order is by group, never by x.
    d,m=len(truth),len(truth[0])
    assert d<=128 and len(old)<=k
    rng=Random(seed)
    alpha=[rng.randrange(ORDER) for _ in range(jobs)]
    if isolated:
        from random import SystemRandom
        pi=SystemRandom().sample(range(d),d)
    else:
        pi=rng.sample(range(d),d)
    reg=[bytearray((2*s+jobs)*R) for _ in range(m)]
    n0=2*s*R
    queue=[]
    for group in range(d):
        x=pi[group]
        # Caches below are optional test acceleration, entirely input-independent.
        main=fixture[x] if fixture else [code(x,d,r,j) for r in range(n0) for j in (0,1)]
        check=[check_h(v,j) for a in alpha for v in coeff(power(a,x)) for j in (0,1)]
        for q in range(m):
            for n,h in enumerate(main+check):
                r,j=divmod(n,2)
                coin=rng.choice((-1,1))
                a=send(reg,r,x,q,j,coin,d,old,h)
                queue.append((q,r,coin,int(a==truth[x][q])^int(noise and not queue)))
    # Group identifiers, actions and x do not appear in the learner's input.
    del pi,x,main,check
    rng.shuffle(queue)
    for q,r,coin,result in queue:
        receive(reg,q,r,coin,result)
    rules,flag,raw=decide(reg,d,s,k,old,alpha)
    # Below this line all comparisons are reference-only, never sent to decide().
    actual=[len(boundaries([int(read(old,i,q)!=truth[i][q]) for i in range(d)]))
            for q in range(m)]
    if not noise and max(actual)<=s:
        assert flag=='ok'
        if raw<=k:
            assert checker(rules,truth)
    b0,b1=[set(v[0] for v in z)-{0} for z in (old,rules)]
    return rules,dict(cuts=actual,status=flag,raw=raw,slots=len(rules),splits=len(b1-b0),
                     merges=len(b0-b1),wrong=sum(read(rules,x,q)!=v for x,row in enumerate(truth)
                                                   for q,v in enumerate(row)),requests=len(queue),
                     trits=sum(map(len,reg)),points=jobs,rules=rules)


def simpler(d):
    # One contiguous error region, integer total + bit-weighted first moment.
    # Each bit count can be obtained from signed sums, no post-release query.
    bits=ceil(log2(d))
    n=0
    prefix=[[0] for _ in range(bits)]
    for i in range(d):
        for j,row in enumerate(prefix):
            row.append(row[-1]+(1-2*((i>>j)&1)))
    for a in range(d):
        for b in range(a+1,d+1):
            E=b-a
            S=sum(((E-(row[b]-row[a]))//2)<<j for j,row in enumerate(prefix))
            left=(2*S//E-E+1)//2
            assert (left,left+E)==(a,b)
            n+=1
    return dict(cases=n,probes_per_key=1+bits,
                example_collision={'A':[0,3],'B':[1,2],'length':2,'sum':3})


def passive_check():
    # Public group and a single hidden wrong key, s<=2. Count distinct necessary states.
    # Distinct permutations force different vectors of outputs indexed by J.
    from itertools import permutations
    out=[]
    for d in (3,4,5,6,7,8):
        outputs=set()
        for perm in permutations(range(d)):
            outputs.add(tuple(perm[j] for j in range(d)))
        assert len(outputs)==factorial(d)
        out.append([d,len(outputs)])
    return out


def experiment():
    from study import calendar,scenario
    import tzdata
    data=calendar(128)
    res=dict(version=tzdata.__version__,interval=simpler(128),permutation=passive_check(),
             failure_bound=(127/243)**16,passive_lower_bits=log2(factorial(128)))
    for name,source,k,s in [('calendar',list(data.values()),12,4),
                            ('capped',list(data.values()),5,4),
                            ('edits',scenario(128,4),6,6)]:
        old=[(0,(-1,)*4)]
        rows=[]
        fixture=[[code(x,128,r,j) for r in range(2*s*R) for j in (0,1)] for x in range(128)]
        for i,table in enumerate(source):
            truth=[tuple(int(a) for a in row) for row in table]
            old,row=cohort(truth,old,s,k,405+i,fixture=fixture)
            if i+1<len(source):
                row['next_correct']=sum(int(read(old,j,q)==v) for j,xx in enumerate(source[i+1]) for q,v in enumerate(xx))
            rows.append(row)
        res[name]=rows
    # Explicit alias for s=1: 4 changes with zero total and zero first moment.
    # Search for it on a small domain without consulting any verification challenge.
    d=12
    alias=next((a,b,c,e) for a,b,c,e in combinations(range(d),4) if add(a,c)==add(b,e))
    truth=[((-1)**sum(j<=x for j in alias),) for x in range(d)]
    old=[(0,(1,))]
    _,blind=cohort(truth,old,1,6,371,jobs=0)
    _,guarded=cohort(truth,old,1,6,371)
    assert blind['status']=='ok' and blind['wrong'] and guarded['status']=='reject-check'
    res['overload']={'positions':alias,'unchecked':blind,'checked':guarded}
    res['noise']=cohort([(1,)]*d,old,1,6,113,noise=True)[1]
    return res

if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
