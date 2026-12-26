"""Compile exact delayed split/merge contrasts into bounded-width audits.
Blocks are disjoint bit masks. Zero coefficients are removed before state allocation.
"""
from collections import Counter
from itertools import combinations
from functools import lru_cache
import json


def union(blocks):
    out=0
    for b in blocks:
        if not b or b&out:
            raise ValueError("Need disjoint nonempty blocks")
        out|=b
    return out


def coarsen(blocks,cuts):
    groups=[]
    active=0
    for i,v in enumerate(blocks):
        active|=v
        if i in cuts or i==len(blocks)-1:
            groups.append(active)
            active=0
    return tuple(groups)


@lru_cache(maxsize=128)
def weights(k,s):
    if k<0 or s<0:
        raise ValueError("Bad order")
    if k<=2*s+1:
        return ((tuple(range(max(k-1,0))),1),)
    # All A coverable by <=s pairs of adjacent boundaries. At either
    # endpoint a singleton can be extended inwards; s=0 adds the empty set.
    n=k-1
    family={frozenset()}
    for _ in range(s):
        old=list(family)
        for a in old:
            for i in range(n-1):
                for pair in ((i,),(i+1,),(i,i+1)):
                    family.add(a.union(pair))
    w=Counter()
    for a in family:
        for size in range(len(a)+1):
            sign=(-1)**(len(a)-size)
            for c in combinations(sorted(a),size):
                w[c]+=sign
    return tuple(sorted((c,v) for c,v in w.items() if v))


def local(a,b,external,order):
    union((a,b)+tuple(external))
    recipe=Counter()
    for cuts,coef in weights(len(external),order-1):
        q=coarsen(external,cuts)
        recipe[tuple(sorted(q+(a,b)))]+=coef
        recipe[tuple(sorted(q+(a|b,)))]-=coef
    assert all(len(row)<=2*order+1 for row in recipe)
    return {row:w for row,w in recipe.items() if w}


def check():
    # For each required tuple of exact external blocks, verify the
    # identity on its inclusion indicator. Only tuples observed on a row
    # or the target can have any nonzero coefficient.
    cases=entries=0
    for k in range(0,13):
        q=tuple(1<<i for i in range(k))
        for s in range(5):
            sums=Counter()
            rule=weights(k,s)
            for c,w in rule+((tuple(range(max(k-1,0))),-1),):
                merged=coarsen(q,c)
                assert len(merged)<=2*s+1 or w==-1
                for degree in range(s+1):
                    for key in combinations(merged,degree):
                        sums[key]+=w
            assert not any(sums.values()),(k,s)
            entries+=len(sums)
            cases+=1
    rows=[]
    for k in (3,4,8,16,32,64,128):
        recipe=local(1,2,tuple(1<<(i+2) for i in range(k)),2)
        assert len(recipe)==4*k-10
        rows.append({"external":k,"calls":len(recipe),"width":max(map(len,recipe)),
                     "unique_states":len({g for row in recipe for g in row}),
                     "abs_sum":sum(map(abs,recipe.values()))})
    # Pair interactions suffice to produce a 5-way all-different trap:
    # a partition lattice term is the number of equivalence refinements
    # weighted by block Moebius coefficients.
    from routing import partitions
    from math import factorial,prod
    traps=[]
    for r in (1,2,3):
        d=2*r+1
        ps=list(partitions((1<<d)-1,d))
        terms=[]
        for pi in ps:
            blocks=[g for g in pi if g.bit_count()>1]
            assert len(blocks)<=r
            terms.append((blocks,prod((-1)**(g.bit_count()-1)*factorial(g.bit_count()-1)
                                      for g in blocks)))
        tested=0
        for p in ps:
            value=sum(mu for groups,mu in terms if all(any(g&h==g for h in p) for g in groups))
            assert value==int(len(p)==d)
            tested+=1
        traps.append({"r":r,"tests":tested,"indistinguishable_below":d})
    # Deliberate misspecification: treat the order-3 all-singleton score
    # as order 2. All <=5-slot rows vanish although the gain is 1.
    wrong=local(1,2,tuple(1<<i for i in range(2,7)),2)
    estimate=sum(w*int(len(p)==7) for p,w in wrong.items())
    assert estimate==0
    return dict(external_cases=cases,unique_basis_tests=entries,order2=rows,traps=traps,
                misspecified={"estimate":estimate,"true":1})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
