"""Exact finite population sums and one-dimensional convex minimax.
Only data-free integer partitions are enumerated, no permutation histories.
"""
from math import factorial as fact, comb, prod
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from functools import lru_cache

def partitions(n,stop):
    if n==0:
        yield ()
        return
    for z in range(min(n,stop),0,-1):
        for p in partitions(n-z,z):yield (z,)+p

def states(shape):
    return fact(sum(shape))//prod(fact(j) for j in shape)

@lru_cache(None)
def parts(n):
    return sorted((states(B),B) for B in partitions(n,n))

@lru_cache(None)
def populations(shape,k):
    n=sum(shape)
    h=Counter()
    def walk(i,left,mass,a,b):
        if i==len(shape):
            if left==0:h[(a,b)]+=mass
            return
        z=shape[i]
        for j in range(max(0,left-sum(shape[i+1:])),min(z,left)+1):
            walk(i+1,left-j,mass*comb(z,j),min(a,j/z),max(b,j/z))
    walk(0,k,1,1.,0.)
    assert sum(h.values())==comb(n,k)
    return [(w/comb(n,k),a,b) for (a,b),w in h.items()]

def value(h,t):
    r=0.
    for p,a,b in h:
        x=t+(1-t)*a;y=t+(1-t)*b
        r+=p*max(x*x,y*y)
    return r

def slope_stats(h,t,side):
    inside=outside=risk=0.
    for p,a,b in h:
        x=t+(1-t)*a;y=t+(1-t)*b
        # At a tie, extreme signed measures give extreme slopes.
        f,r=(x,a) if x*x-y*y>side*1.e-10 else (y,b)
        inside+=p*f*r;outside+=p*f*(1-r);risk+=p*f*f
    return outside,inside,risk

def solve(n,k,M):
    assert 1<=k<n and M>=n
    menu={B:populations(B,k) for c,B in parts(n) if c<=M}
    def dual(t):return max((value(h,t),B) for B,h in menu.items())
    l=-2.*n;r=1.
    for _ in range(65):
        t=(l+r)/2
        B=dual(t)[1]
        if slope_stats(menu[B],t,0)[0]>=0:r=t
        else:l=t
    t=(l+r)/2 if M<fact(n)//fact(k) else 0.
    v=dual(t)[0]
    low=min((slope_stats(h,t,-1),B,-1) for B,h in menu.items() if value(h,t)>v-1.e-8)
    high=max((slope_stats(h,t,1),B,1) for B,h in menu.items() if value(h,t)>v-1.e-8)
    a=low[0][0];b=high[0][0]
    assert a<1.e-7 and b>-1.e-7,(n,k,M,a,b,t)
    f=min(1.,max(0.,b/(b-a))) if b-a>1.e-12 else 1.
    mix=[(z,B,side) for z,(stat,B,side) in [(f,low),(1.-f,high)] if z>1.e-9]
    x,y,w=[(f*low[0][j]+(1-f)*high[0][j])/v for j in range(3)]
    bias=max(abs(x),abs(y-1.))
    assert bias<1.e-6 and abs(w-1.)<1.e-6
    cover=max((sum(p*b for p,a,b in h),B) for B,h in menu.items())
    assert (cover[0]>1-1.e-10)==(M>=fact(n)//fact(k))
    if M==n:
        d=k/(2*n-k-2)
        assert abs(v-(k/n+(1-k/n)*d*d))<1.e-7
    return dict(n=n,k=k,M=M,threshold=fact(n)//fact(k),error=1.-cover[0],execute=cover[1],
                risk=1/v,t=t,credit=mix,ipw=n/k,coefficient_error=bias)

def check_labels(row):
    # Independently enumerate all subsets against every chosen shape.
    n,k=row['n'],row['k']
    err=0.
    for f,B,side in row['credit']:
        stats=Counter()
        for S in combinations(range(n),k):
            i=0;freq=[]
            for z in B:
                freq.append(sum(j in S for j in range(i,i+z))/z);i+=z
            stats[min(freq),max(freq)]+=1
        assert len(stats)==len(populations(B,k))
        for mass,a,b in populations(B,k):
            err=max(err,abs(stats[a,b]/comb(n,k)-mass))
    return err

if __name__=='__main__':
    rows=[solve(n,k,M) for n in range(2,11) for k in range(1,n)
          for M in sorted(set(c for c,B in parts(n) if n<=c<=fact(n)//fact(k)))]
    cases=[row for row in rows if row['n']==8 and row['k']==4]
    diff=[r for r in rows if r['error']>1.e-8 and
          abs(value(populations(r['execute'],r['k']),r['t'])-1/r['risk'])>1.e-5]
    double=[r for r in rows if len(set(B for f,B,s in r['credit']))>1]
    e=max(map(check_labels,rows))
    z={'problems':len(rows),'max_coeff_error':max(r['coefficient_error'] for r in rows),
       'max_count_error':e,'different_active':len(diff),'different_shapes_in_mixture':len(double),
       'first_different':diff[:1],'first_mixed':double[:1],'n8k4':cases,'all':rows}
    print({k:v for k,v in z.items() if k not in ('all','n8k4')})
    for r in cases:print(r['M'],r['execute'],round(r['error'],5),r['credit'],round(r['risk'],6))
    Path(__file__).with_suffix('.json').write_text(json.dumps(z,indent=1)+'\n',encoding='utf8')
