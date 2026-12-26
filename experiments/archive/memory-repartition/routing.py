"""Delayed restructuring of exact, writable, routed states. Small-neighbourhood reference.
A group G is a bitmask of atoms. A class is a bitmask of groups, bit index G.
A partition is a tuple of nonempty groups. Historical event lists are only used by tests.
"""
from itertools import combinations, permutations
from functools import lru_cache
from collections import defaultdict
import json
from random import Random


def bits(mask):
    while mask:
        b=mask & -mask
        yield b.bit_length()-1
        mask-=b


def partitions(mask,k):
    if not mask:
        yield ()
        return
    if k<1:
        return
    first=mask & -mask
    other=mask-first
    sub=other
    while True:
        for rem in partitions(other-sub,k-1):
            yield (first+sub,)+rem
        if sub==0:
            return
        sub=(sub-1)&other


def product_mask(p):
    return sum(1<<g for g in p)


def pools(d):
    return tuple(sum(1<<g for g in range(1,1<<d) if (g>>h)&1) for h in range(d))


class Planner:
    def __init__(self,d,cap,plans,protected,scores,lookahead=True,cache=16384):
        self.d,self.cap=d,cap
        self.routes=pools(d)
        self.plans=tuple(plans)
        self.need=tuple(map(product_mask,plans))
        self.keep=product_mask(protected)
        self.scores=tuple(tuple(v) for v in scores)
        self.best=tuple(map(max,self.scores))
        self.lookahead=lookahead
        if cap<len(protected) or self.keep not in self.need:
            raise ValueError('Protected plan must be affordable and available')
        self.worst=lru_cache(maxsize=cache)(self._worst)
        self.select=lru_cache(maxsize=cache)(self._select)
        self.loss=lru_cache(maxsize=cache)(self._loss)

    def feasible(self,classes):
        live=sum(classes)
        return [i for i,n in enumerate(self.need) if (n&live)==n]

    def _loss(self,classes):
        ok=self.feasible(classes)
        return max(b-max(v[i] for i in ok) for v,b in zip(self.scores,self.best))

    def split(self,classes,h):
        on=self.routes[h]
        return tuple(sorted(x for c in classes for x in (c&on,c&~on) if x))

    def _select(self,classes,remaining,left):
        if len(classes)<=self.cap:
            return classes
        compulsory=tuple(c for c in classes if c & self.keep)
        spare=tuple(c for c in classes if not (c & self.keep))
        def evaluate(sub):
            k=tuple(sorted(compulsory+sub))
            loss=self.loss(k)
            risk=self.worst(k,remaining,left) if self.lookahead else loss
            return (risk,loss,-len(self.feasible(k)),k)
        return min(evaluate(sub) for sub in combinations(spare,self.cap-len(compulsory)))[-1]

    def _worst(self,classes,remaining,left):
        ans=self.loss(classes)
        if left:
            for h in bits(remaining):
                r=remaining^(1<<h)
                sub=self.select(self.split(classes,h),r,left-1)
                ans=max(ans,self.worst(sub,r,left-1))
        return ans

    def choose(self,classes,outcome):
        return max(self.feasible(classes),key=lambda i:self.scores[outcome][i])


class Memory:
    def __init__(self,planner,start,limit):
        # start is an exact map from feasible group to state (immutable, hashable).
        # It may be generated from a common initial value, or from a previous bank.
        self.p=planner
        self.free=(1<<planner.d)-1
        self.left=limit
        grouped=defaultdict(int)
        for g,s in start.items():
            grouped[s]|=1<<g
        self.bank={mask:s for s,mask in grouped.items()}
        if sum(self.bank)&planner.keep!=planner.keep:
            raise ValueError("Protected state unavailable")
        if any(n & sum(self.bank) != n for n in planner.need):
            raise ValueError("Score table must be restricted to initial executable plans")
        self.retain()
        self.calls=0
        self.peak=len(self.bank)

    def classes(self):
        return tuple(sorted(self.bank))

    def retain(self):
        kept=self.p.select(self.classes(),self.free,self.left)
        self.bank={c:self.bank[c] for c in kept}

    def write(self,h,op):
        if (self.free>>h)&1:
            if not self.left:
                raise ValueError('Declared distinct-write support exceeded')
            self.left-=1
            self.free^=1<<h
        on=self.p.routes[h]
        split={}
        for c,s in self.bank.items():
            if c&on:
                split[c&on]=op(s)
                self.calls+=1
            if c&~on:
                split[c&~on]=s
        self.bank=split
        self.peak=max(self.peak,len(split))
        self.retain()

    def states(self):
        return {g:s for c,s in self.bank.items() for g in bits(c)}

    def deploy(self,y):
        pick=self.p.choose(self.classes(),y)
        states=self.states()
        return pick,{g:states[g] for g in self.p.plans[pick]}


def initial(d,value):
    return {g:value for g in range(1,1<<d)}


def static(d,L,cap,plans,scores):
    # Exhaustive fixed menu. Allows identical states to share slots, no prepayment.
    tests=[sum(1<<i for i in t) for t in combinations(range(d),L)]
    best=10**9
    for n in range(1<<len(plans)):
        chosen=[i for i in bits(n|1)]
        groups={g for i in chosen for g in plans[i]}
        if all(len({g&t for g in groups})<=cap for t in tests):
            best=min(best,max(max(v)-max(v[i] for i in chosen) for v in scores))
    return best


def example(scores,L,cap=3):
    plans=((7,),(1,6),(2,5),(4,3))
    result={"fixed_worst":static(3,L,cap,plans,scores)}
    for look in (False,True):
        p=Planner(3,cap,plans,plans[0],scores,look)
        root=Memory(p,initial(3,()),L)
        bound=p.worst(root.classes(),root.free,L)
        losses=[]
        for order in permutations(range(3),L):
            m=Memory(p,initial(3,()),L)
            trace=[]
            for h in order:
                m.write(h,lambda s:s+(h,))
                trace.append([list(bits(c)) for c in m.classes()])
            for y,v in enumerate(scores):
                i,contents=m.deploy(y)
                losses.append(max(v)-v[i])
                for g,state in contents.items():
                    assert state==tuple(h for h in order if g&(1<<h))
            if order==tuple(range(L)):
                first=trace
        assert abs(max(losses)-bound)<1e-10
        result["planner" if look else "myopic"]=dict(worst=max(losses),mean=sum(losses)/len(losses),
                                                       first_trace=first)
    return result


def test():
    case1=example([(0,0,1,1),(0,1,0,1),(0,1,1,0)],2)
    case2=example([(0,10,0,9),(0,0,10,9)],3)
    assert case1['planner']['worst']==0 and case1['fixed_worst']==1
    assert case2['planner']['worst']==1 and case2['myopic']['worst']==10
    # Chronological reference replay with equality, overwrites, and repeated tags.
    rng=Random(229)
    checked=deployed=0
    for case in range(36):
        d=4
        plans=tuple(partitions(15,3))
        scores=[[rng.randrange(21) for _ in plans] for _ in range(3)]
        p=Planner(d,4,plans,(15,),scores)
        m=Memory(p,initial(d,0),4)
        history=[]
        def replay(g):
            x=0
            for h,mapping in history:
                if g&(1<<h):
                    x=mapping[x]
            return x
        for i in range(42):
            h=rng.randrange(d)
            mapping=tuple(rng.randrange(6) for _ in range(6))
            history.append((h,mapping))
            m.write(h,mapping.__getitem__)
            assert len(m.bank)<=4 and m.peak<=8
            for g,s in m.states().items():
                assert replay(g)==s
                checked+=1
        _,live=m.deploy(case%3)
        # Deploy for real, including the next updates.
        for _ in range(25):
            h=rng.randrange(d)
            mapping=tuple(rng.randrange(6) for _ in range(6))
            history.append((h,mapping))
            for g in live:
                if g & (1<<h):
                    live[g]=mapping[live[g]]
                assert replay(g)==live[g]
                deployed+=1
        p.select.cache_clear()
        p.worst.cache_clear()
        p.loss.cache_clear()
    return dict(adaptive=case1,anticipation_units_tenths=case2,checked=checked,after_deploy=deployed)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(test(),indent=2))
