"""Single suppression, one pass. Coalesce equal state/type, fall back to IID deletion reservoirs."""
from collections import Counter, defaultdict
from random import Random
import json
import math


class Retrospective:
    def __init__(self, initial, slots, seed, exact_start=True):
        if slots<1:
            raise ValueError("slots must be positive")
        self.t=0
        self.main=initial
        self.hist=Counter()
        self.slots=slots
        self.sampled=not exact_start
        self.rng=Random(seed)
        self.overflow=None
        self.max_live=0

    def add(self,edit,kind):
        self.t+=1
        old=self.main
        self.main=edit(old)
        # Key is the complete future-relevant state AND edit type.
        # Counter mass omitted from hist is already equal to the real state.
        new=Counter()
        if self.sampled:
            replacement=0
            for pair,n in self.hist.items():
                redraw=sum(self.rng.randrange(self.t)==0 for _ in range(n))
                replacement+=redraw
                if n>redraw:
                    s,b=pair
                    after=edit(s)
                    if after!=self.main:
                        new[after,b]+=n-redraw
            dead=self.slots-sum(self.hist.values())
            replacement+=sum(self.rng.randrange(self.t)==0 for _ in range(dead))
            if self.main!=old and replacement:
                new[old,kind]+=replacement
        else:
            for (s,b),n in self.hist.items():
                after=edit(s)
                if after!=self.main:
                    new[after,b]+=n
            if old!=self.main:
                new[old,kind]+=1
            if len(new)>self.slots:
                self.sampled=True
                self.overflow=self.t
                # Sample with replacement, including vanished histories.
                choices=list(new)+[None]
                counts=list(new.values())+[self.t-sum(new.values())]
                # Use integer draws instead of rounding probabilities.
                selected=Counter()
                for _ in range(self.slots):
                    u=self.rng.randrange(self.t)
                    for key,w in zip(choices,counts):
                        if u<w:
                            if key is not None:
                                selected[key]+=1
                            break
                        u-=w
                new=selected
        self.hist=new
        self.max_live=max(self.max_live,len(new))
        assert len(new)<=self.slots and sum(new.values())<=(self.slots if self.sampled else self.t)

    def ticket(self):
        # States must be immutable. If label is delayed, this ticket is charged.
        return self.main,tuple(self.hist.items()),(self.slots if self.sampled else self.t)

    @staticmethod
    def estimate(ticket,score):
        main,hist,den=ticket
        if not den:
            return {}
        actual=score(main)
        z=Counter()
        for (s,b),w in hist:
            z[b]+=(score(s)-actual)*w/den
        return dict(z)


def ground(initial,edits,kinds,score):
    def run(skip):
        x=initial
        for i,edit in enumerate(edits):
            if i!=skip:
                x=edit(x)
        return score(x)
    y=run(-1)
    z=Counter()
    for i,b in enumerate(kinds):
        z[b]+=(run(i)-y)/len(kinds)
    return z


def verify():
    rng=Random(243)
    checked=0
    for _ in range(100):
        edits=[]
        kinds=[]
        m=Retrospective(0,25,233)
        pending=[]
        for t in range(1,26):
            mp=tuple(rng.randrange(6) for _ in range(6))
            edits.append(lambda s,f=mp:f[s])
            kinds.append(rng.randrange(4))
            m.add(edits[-1],kinds[-1])
            pending.append(m.ticket())
        for t,ticket in enumerate(pending,1):
            g=lambda x: (x+2*t)%5/2-1
            truth=ground(0,edits[:t],kinds[:t],g)
            trial=m.estimate(ticket,g)
            assert max(abs(trial.get(k,0)-truth[k]) for k in range(4))<1e-12
            checked+=1
    # A forced overflow with coalescence and later edits.
    edits=[lambda s,i=i:s^(i+1) for i in range(10)]+[lambda s:s%8,lambda s:s^3]
    types=[i%3 for i in range(len(edits))]
    score=lambda s:(s%3)-1
    target=ground(0,edits,types,score)
    obs=Counter()
    trials=16000
    for rep in range(trials):
        m=Retrospective(0,3,rep)
        for e,b in zip(edits,types):
            m.add(e,b)
        assert m.overflow==4
        obs.update(m.estimate(m.ticket(),score))
    err=max(abs(obs[k]/trials-target[k]) for k in range(3))
    assert err<.02
    return dict(exact_prefixes=checked,overflow_trials=trials,max_abs=err)


def xor_decisions():
    # Generate real XOR streams and evaluate late parity masks.
    runs=200
    results=[]
    rng=Random(38)
    for r in (1,4,16):
        k=16
        for slots in (2,8,32,128):
            errors=[0.,0.]
            switches=0
            for j in range(runs):
                outcomes=[(1<<24)+(ell<<20)+rng.getrandbits(20) for b in range(r) for ell in range(k)]
                pairs=[(y,i//k) for i,y in enumerate(outcomes)]*2
                rng.shuffle(pairs)
                banks=[Retrospective(0,slots,193*j+1,exact_start=a) for a in (False,True)]
                for y,b in pairs:
                    for m in banks:
                        m.add(lambda s:s^y,b)
                assert banks[0].main==banks[1].main==0
                switches+=banks[1].sampled
                h=rng.getrandbits(24)
                def score(s):
                    return (1-2*((s&h).bit_count()%2)) if s else 0
                truth=Counter()
                for y,b in pairs:
                    truth[b]+=score(y)/len(pairs)
                for idx,m in enumerate(banks):
                    z=m.estimate(m.ticket(),score)
                    errors[idx]+=sum(abs(v) for b,v in truth.items() if (v>0)!=(z.get(b,0)>0))/runs
            results.append(dict(groups=r,slots=slots,sampled=errors[0],coalesced=errors[1],
                                overflow=switches/runs))
    return results


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps({"checks":verify(),"xor":xor_decisions()},indent=2))
