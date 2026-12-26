"""Strong non-adaptive and adaptive comparisons for several disjoint error intervals."""
import json
from random import SystemRandom
from math import ceil,log2
from closed import R,ORDER,cohort,read,code


def probes(points,d):
    def total(left,right):
        # A group count from a pair of signed sums. No per-example log required.
        a=-2*sum(points)
        h=-2*sum(z*(1-2*int(left<=x<right)) for x,z in enumerate(points))
        return (h-a)//4
    E=sum(points)
    S=sum(x*e for x,e in enumerate(points))
    direct=False
    if E:
        if 2*S%E==0 and (2*S//E-E+1)%2==0:
            left=(2*S//E-E+1)//2
            direct=all(e==int(left<=x<left+E) for x,e in enumerate(points))
    calls=1
    frontier=[(0,d,E)]
    out=[0]*d
    rounds=1
    while frontier:
        pending=[]
        nexts=0
        for a,b,num in frontier:
            if num in (0,b-a):
                out[a:b]=[int(num>0)]*(b-a)
                continue
            j=(a+b)//2
            L=total(a,j)
            calls+=1
            nexts+=1
            pending.extend(((a,j,L),(j,b,num-L)))
        if nexts:
            rounds+=1
        frontier=pending
    assert out==points
    return dict(count=E,first_moment=S,one_interval_exact=direct,pool_scans=calls,
                pool_feedback_rounds=rounds,pool_queries=calls*d)


def benchmark():
    rng=SystemRandom()
    d=128
    k=8
    ref=[(0,(1,))]
    logs=[]
    for example,segments in enumerate([[(9,72)],[(7,39),(75,122)],[(1,27),(43,70),(89,120)]]):
        p=[int(any(a<=i<b for a,b in segments)) for i in range(d)]
        truth=[(1-2*e,) for e in p]
        s=2*len(segments)
        row=probes(p,d)
        old,result=cohort(truth,ref,s,k,rng.getrandbits(96),isolated=True)
        assert result['status']=='ok' and result['wrong']==0
        row.update(segments=segments,exact=result)
        logs.append(row)
    # Each raw stored pair has a known public task number. Storing each key once
    # plus one action per key achieves reconstruction in one nonadaptive sweep.
    return dict(raw_unpacked_bits=d*(ceil(log2(d))+1),raw_requests=d,rows=logs)


if __name__=='__main__':
    print(json.dumps(benchmark(),indent=2))
