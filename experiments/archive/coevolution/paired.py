"""Exact enumeration of two task streams sharing the same interface, with opposite rewards."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json

def solve(target):
    # Histories entering A have four signatures (role, X); B and both axes
    # share the zero/abstain code by design. The available read strengths
    # for A were certified separately by the reachability calculation.
    signatures=list(product(range(2),(-1,1)))
    result=[]
    for bits in product((0,1), repeat=4):
        table={s:-s[1]*Q(1,4)*bits[k] for k,s in enumerate(signatures)}
        score=Q(0)
        children=[Q(0), Q(0)]
        for r,x,c,d0,d1 in product((0,1),(-1,1),(-1,1),(-1,1),(-1,1)):
            d=(d0,d1)
            ey=Q(1,2)-x*c*(Q(23,100)*(1 if target==r else -1)+Q(22,100)*d[r])
            assert 0<=ey<=1
            weight=Q(2,5)/32
            # The child probe is audited with an independent fair read.
            f=table[r,x]*c
            score+=weight*ey*f
            for i in range(2):
                children[i]+=weight*ey*f*d[i]
        result.append((score,bits,children))
    result.sort(reverse=True)
    s,bits,children=result[0]
    assert s==Q(23,2000) and result[1][0]<s
    assert children[target]==Q(11,1000) and children[1-target]==0
    pooled=next(z for z in result if z[1]==(1,1,1,1))
    assert pooled[0]==0 and pooled[2]==[Q(11,1000)]*2
    return dict(target=target,signature_order=signatures,selected_mask=bits,
                number_of_tables=len(result),max_gain=float(s),next_credits=list(map(float,children)),
                unselective_gain=float(pooled[0]),unselective_next_credits=list(map(float,pooled[2])))
if __name__ == '__main__':
    report=[solve(i) for i in range(2)]
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report)