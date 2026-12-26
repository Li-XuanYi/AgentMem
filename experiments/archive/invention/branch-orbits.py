"""Exact enumeration for anonymous same-origin equality experiments. No external packages."""
from collections import Counter, deque
from math import prod, factorial
from fractions import Fraction
from pathlib import Path
import json


def subspaces(d):
    zero = frozenset([0])
    seen, todo = {zero}, deque([zero])
    while todo:
        h = todo.popleft()
        for i in range(1,1<<d):
            if i not in h:
                v = h.union(x^i for x in h)
                if v not in seen:
                    todo.append(v)
                    seen.add(v)
    return sorted(seen,key=lambda a:(len(a),sorted(a)))


def partition(paths,h):
    # Canonicalized equivalence classes of simultaneous outputs at a root.
    seen={}
    return tuple(seen.setdefault(min(x^u for u in h),len(seen)) for x in paths)


def all_partitions(n):
    if n==1:
        yield (0,)
        return
    for p in all_partitions(n-1):
        for j in range(2+max(p)):
            yield p+(j,)


def counts(weights,paths):
    out = Counter()
    for h,n in weights.items():
        out[partition(paths,h)]+=n
    return out


def exact(d):
    subs = subspaces(d)
    mob = {}
    for h in reversed(subs):
        co=d-(len(h).bit_length()-1)
        mob[h]=-sum(mob[g] for g in mob if h<g) if co else 1
        assert mob[h]==(-1)**co*2**(co*(co-1)//2)
        assert 2*mob[h]%(1<<co)==0
    m = prod(1+2**i for i in range(d))
    pos={h:2*k for h,k in mob.items() if k>0}
    neg={h:-2*k for h,k in mob.items() if k<0}
    assert sum(pos.values())==sum(neg.values())==m
    # Every family of paths lying in a proper affine subspace has matching
    # complete equality laws: distributions of the restricted stabilizers agree.
    for l in subs[:-1]:
        diff=Counter()
        for h,v in mob.items():
            diff[h&l]+=2*v
        assert all(t==0 for t in diff.values())
    paths=[0]+[1<<i for i in range(d)]
    p,q=counts(pos,paths),counts(neg,paths)
    hist=[]
    for k in range(1,d+2):
        case=[a for a in all_partitions(d+1) if 1+max(a)==k]
        delta=2*(-1)**(k-1)*factorial(k-1)
        assert all(p[a]-q[a]==delta for a in case)
        hist.append([k,len(case),sum(p[a] for a in case),sum(q[a] for a in case),delta])
    assert sum(x[2] for x in hist)==sum(x[3] for x in hist)==m
    tv=Fraction(sum(abs(x[2]-x[3]) for x in hist),2*m)
    assert tv==Fraction(sum(x[1]*factorial(x[0]-1) for x in hist),m)
    # A very wide query identifies each stabilizer in one go.
    assert not (set(counts(pos,list(range(1<<d))))&set(counts(neg,list(range(1<<d)))))
    return dict(d=d,roots_per_world=m,proper_subspaces=len(subs)-1,min_branches=d+1,
                counts_by_blocks=hist,tv_at_minimum=str(tv),bayes_accuracy=str((1+tv)/2),
                all_equal_gap=str(Fraction(2,m)),tv_all_tools=1)


def fano():
    # Each generator combines simultaneous point and contragredient actions.
    def op(i,j):
        return tuple(x^(((x>>j)&1)<<i) for x in range(8))
    I=tuple(range(8))
    generators={(i,j):(op(i,j),op(j,i)) for i in range(3) for j in range(3) if i!=j}
    def compose(p,q):
        return tuple(tuple(x[t] for t in y) for x,y in zip(p,q))
    start=(I,I)
    found,todo={start},deque([start])
    while todo:
        a=todo.popleft()
        for g in generators.values():
            b=compose(g,a)
            if b not in found:
                found.add(b)
                todo.append(b)
    assert len(found)==len({g[0] for g in found})==168
    def agree(a,b):
        return [sum(x[i]==y[i] for i in range(1,8)) for x,y in zip(a,b)]
    def common(a,b):
        return [sum(x[i]==y[i]==i for i in range(1,8)) for x,y in zip(a,b)]
    n=0
    for a in found:
        for b in found:
            i,j=agree(a,b)
            assert i==j
            n+=1
    u=common(generators[0,1],generators[0,2])
    v=common(generators[0,1],generators[2,1])
    assert u==[1,3] and v==[3,1]
    return dict(elements=len(found),ordered_pairs=n,roots=7,first_common=u,second_common=v)


if __name__=='__main__':
    result={'elementary':[exact(d) for d in range(1,6)],'fano':fano()}
    print([(a['d'],a['roots_per_world'],a['tv_at_minimum']) for a in result['elementary']])
    print(result['fano'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
