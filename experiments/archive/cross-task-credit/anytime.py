"""Anytime dyadic path using random bits. No horizon or history.
The bound applies to simultaneous active cuts, not integer bit lengths.
"""
import json
from collections import Counter
from random import Random
from itertools import permutations
from credit_path import Path, replay


class Anytime:
    def __init__(self, initial, cap, rng):
        if cap < 2:
            raise ValueError("The anytime second moment requires B>=2.")
        self.k, self.rng = cap, rng
        self.prefix = self.depth = self.seen = 0
        self.full = initial
        self.path = Path(initial)

    def add(self, transform, tag, tag_at=None):
        self.full = transform(self.full)
        cell = self.rng.getrandbits(self.depth)
        if cell < self.prefix:
            self.path.apply(transform)
        if cell != self.prefix:
            return
        pos = self.rng.randrange(self.seen+1)
        self.seen += 1
        if tag_at is not None:
            tag = tag_at(self.path.states[sum(c<pos for c in self.path.cuts)])
        self.path.cuts = [c+(c>=pos) for c in self.path.cuts]
        self.path.apply(transform, pos, tag)
        while len(self.path.cuts)>self.k:
            self.split()

    def split(self):
        # Exact Binomial(n, 1/2) with bounded temporary random-bit buffer.
        blocks, rem = divmod(self.seen,64)
        count = sum(self.rng.getrandbits(64).bit_count() for _ in range(blocks))
        count += self.rng.getrandbits(rem).bit_count()
        mid = sum(c<count for c in self.path.cuts)
        right = self.rng.getrandbits(1)
        self.prefix = 2*self.prefix+right
        self.depth += 1
        if right:
            self.seen -= count
            self.path.cuts = [p-count for p in self.path.cuts[mid:]]
            self.path.tags = self.path.tags[mid:]
            self.path.states = self.path.states[mid:]
        else:
            self.seen = count
            self.path.cuts = self.path.cuts[:mid]
            self.path.tags = self.path.tags[:mid]
            self.path.states = self.path.states[:mid+1]

    def weight(self, j, dense=False):
        # Conditional mean E[2u | rank j] times the inclusion correction.
        return 2*(self.prefix+(j+1)/(self.seen+1)) if dense else (1<<self.depth)

    def credit(self, score, dense=False):
        c = self.path.credit(score)
        return {tag: c[tag]*self.weight(rank,dense)
                for tag,rank in zip(self.path.tags,self.path.cuts)}

    def ticket(self, reader, dense=False):
        """Store immutable readouts, labels and weights before an answer arrives."""
        vals = tuple(reader(s) for s in self.path.states)
        return tuple((tag,vals[i],vals[i+1],self.weight(r,dense))
                     for i,(tag,r) in enumerate(zip(self.path.tags,self.path.cuts)))


def settle(ticket,score):
    return {tag:(score(b)-score(a))*w for tag,a,b,w in ticket}


def check():
    ops = [lambda s:1-s,lambda s:1-s,lambda s:0,lambda s:1-s,lambda s:1-s,lambda s:1-s]
    n = len(ops)
    truth = Counter()
    orders = list(permutations(range(n)))
    for order in orders:
        for t in range(1,n+1):
            group = set()
            last = 0
            for rank,i in enumerate(order):
                if i >= t:
                    continue
                group.add(i)
                y = replay(0,ops,group)
                for mode,w in [(False,1),(True,2*(rank+1)/(n+1))]:
                    truth[mode,t,i] += w*(y-last)/len(orders)
                last = y
    rng = Random(237)
    obs, moment, peak = Counter(),0,0
    runs = 50000
    for _ in range(runs):
        b = Anytime(0,2,rng)
        full = 0
        pending = []
        for i,fn in enumerate(ops):
            b.add(fn,i)
            full = fn(full)
            assert b.full==full and len(b.path.cuts)<=2
            peak = max(peak,b.depth)
            for dense in (False,True):
                receipt = b.ticket(int,dense)
                pending.append((dense,i+1,receipt,b.credit(int,dense)))
        for mode,t,receipt,initial in reversed(pending):
            c = settle(receipt,int)
            assert c==initial
            for j,v in c.items():
                obs[mode,t,j] += v/runs
    errors = [max(abs(obs[k]-truth[k]) for k in truth if k[0]==mode) for mode in (False,True)]
    assert max(errors)<.065
    flips = []
    for t in (16,64,256,1024):
        k=8
        samples=1000
        moment=0
        for _ in range(samples):
            b=Anytime(0,k,rng)
            for j in range(t):
                b.add(lambda s:1-s,j)
            moment += sum(x*x for x in b.credit(int).values())/samples
        assert t*t/k <= moment+1e-7 and moment <= 4*t*t/(k-1)
        flips.append(dict(t=t,cap=k,second_moment=moment,lower=t*t/k,upper=4*t*t/(k-1)))
    return dict(runs=runs,horizon_given=False,orders=len(orders),peak_depth=peak,
                delayed_tickets=runs*n*2,max_abs_error_uniform_dense=errors,flips=flips)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
