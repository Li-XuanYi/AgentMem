"""Sparse linear interval contrast. No outside segment needs to cross the edited seam."""
from itertools import combinations
from collections import Counter
from audit import weights
import json


def minimum_pairs(positions):
    past=-2
    n=0
    for x in sorted(positions):
        if x>past:
            n+=1
            past=x+1
    return n


def adjacent(keys,r,b):
    """keys = ordered cut IDs of the finer partition. b is being deleted."""
    parent=tuple(x for x in keys if x!=b)
    i=keys.index(b)
    lock=[(b,)]
    if i:
        lock.append((keys[i-1],b))
    if i+1<len(keys):
        lock.append((b,keys[i+1]))
    if i and i+1<len(keys):
        lock.append((keys[i-1],keys[i+1]))
    family={frozenset(a) for a in lock}
    for _ in range(r-1):
        old=list(family)
        for sequence in (keys,parent):
            for u in old:
                for j,x in enumerate(sequence):
                    family.add(u.union([x]))
                    if j:
                        family.add(u.union([sequence[j-1],x]))
    pos={x:j for j,x in enumerate(keys)}
    par={x:j for j,x in enumerate(parent)}
    w=Counter()
    for a in family:
        delta=int(minimum_pairs(pos[x] for x in a)<=r)
        if b not in a:
            delta-=int(minimum_pairs(par[x] for x in a)<=r)
        if delta:
            for n in range(len(a)+1):
                for c in combinations(sorted(a),n):
                    w[c]+=delta*(-1)**(len(a)-n)
    return {c:z for c,z in w.items() if z}


def direct(keys,r):
    return Counter({tuple(keys[i] for i in c):z for c,z in weights(len(keys)+1,r)})


def run():
    n=0
    for r in (1,2,3):
        for m in range(1,14):
            keys=tuple(3*i for i in range(m))
            for b in keys:
                ref=direct(keys,r)
                ref.subtract(direct(tuple(a for a in keys if a!=b),r))
                truth={k:x for k,x in ref.items() if x}
                ours=adjacent(keys,r,b)
                assert ours==truth
                assert max(map(len,ours))<=2*r
                n+=1
    sizes=[]
    for q in (8,16,32,64,128,256):
        result=adjacent(tuple(range(q)),2,q//2)
        sizes.append(dict(fine_slots=q+1,nonzero=len(result),l1=sum(map(abs,result.values()))))
    return dict(comparisons=n,sizes=sizes)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(run(),indent=2))
