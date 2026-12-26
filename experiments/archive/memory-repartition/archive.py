"""Cross-version archival credit. The controller never receives previous labels after settle().
The optional exhaustive oracle in experiment() is isolated from the controller.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from functools import lru_cache
from itertools import combinations
from statistics import mean,stdev
from collections import deque,Counter
import json
import numpy as np
from audit import weights
from reconfigure import setup,update,ZERO,predicted

D=12
R=2
M=D-1
MAX_SLOTS=9
MIN_SLOTS=1
START=sum(1<<i for i in range(1,M,2))
FEE=3
DELAY=2
BANK=tuple((1<<j)-(1<<i) for i in range(D) for j in range(i+1,D+1))
INDEX={g:n for n,g in enumerate(BANK)}
TOUCH=tuple([g for g in BANK if (g>>i)&1] for i in range(D))


def cuts(mask):
    return tuple(i for i in range(M) if (mask>>i)&1)


def layout(mask):
    prev=0
    row=[]
    for boundary in cuts(mask)+(M,):
        end=boundary+1
        row.append((1<<end)-(1<<prev))
        prev=end
    return tuple(row)


def readers(masks):
    return np.array([[INDEX[next(g for g in layout(mask) if g>>a&1)] for a in range(D)]
                     for mask in masks],dtype=np.int16)


NARROW=tuple(c for c in range(1<<M) if c.bit_count()<=2*R)
ROW={c:i for i,c in enumerate(NARROW)}
NARROW_READ=readers(NARROW)


@lru_cache(maxsize=512)
def decoder(mask):
    ids=cuts(mask)
    return tuple((ROW[sum(1<<ids[j] for j in sub)],weight)
                 for sub,weight in weights(len(ids)+1,R))


def decode(ledger,mask):
    return sum(int(ledger[j])*w for j,w in decoder(mask))


def audit(ticket,targets,selection):
    # Each tested configuration routes every key to exactly one of its own slots.
    # Only a scalar aggregate per layout is returned to the controller.
    keys,labels=zip(*targets)
    ok=ticket[selection[:,keys]]==np.asarray(labels)
    return ok.sum(1)+2*(ok[:,::2]&ok[:,1::2]).sum(1)


class WorkArea:
    def __init__(self):
        self.state=dict.fromkeys(BANK,ZERO)
        self.history=np.zeros(len(NARROW),dtype=np.int64)
        self.count=0
        self.active=START

    def put(self,h,value):
        for g in TOUCH[h]:
            self.state[g]=update(self.state[g],value)

    def predict(self):
        return np.asarray([predicted(self.state[g]) for g in BANK],dtype=np.int8)

    def settle(self,rewards):
        assert rewards.shape==self.history.shape
        self.history+=rewards
        self.count+=1

    def revise(self,latest,short=False):
        ledger=latest if short else self.history
        n=1 if short else self.count
        keys=[self.active]+[self.active^(1<<i) for i in range(M)
                            if MIN_SLOTS<=(self.active^(1<<i)).bit_count()+1<=MAX_SLOTS]
        scores=[decode(ledger,c)-FEE*n*c.bit_count() for c in keys]
        self.active=keys[scores.index(max(scores))]
        return keys,scores

    def materialize(self):
        return {g:self.state[g] for g in layout(self.active)}


def trial(data,full_read):
    area=WorkArea()
    one=START
    count=Counter()
    live={name:dict.fromkeys(layout(START),ZERO) for name in ('reset','copy','last8')}
    labels=[]
    full=np.zeros(1<<M,dtype=np.int64)
    pending=deque()
    trajectory=[]
    def put(item):
        h,v=item
        labels.append(item) # only the oracle and bounded replay ablation use this list
        area.put(h,v)
        for state in live.values():
            for g in state:
                if (g>>h)&1:
                    state[g]=update(state[g],v)
    def replay(g,last=None):
        z=ZERO
        for h,v in labels[-last:] if last else labels:
            if (g>>h)&1:
                z=update(z,v)
        return z
    for item in data[:48]:
        put(item)
    for t in range(48,len(data)-31,32):
        # Environment queues truth separately from the controller's compact ticket.
        pending.append((area.predict(),data[t:t+16],area.active))
        for row in data[t+16:t+22]:
            put(row)
        if len(pending)>DELAY:
            ticket,truth,origin=pending.popleft()
            narrow=audit(ticket,truth,NARROW_READ)
            area.settle(narrow)
            full+=audit(ticket,truth,full_read) # stripped oracle; never used to select
            count['settled']+=1
            count['arrived_after_rewrite']+=int(origin!=area.active)
            old=area.active
            options,values=area.revise(narrow)
            for c,score in zip(options,values):
                assert score==full[c]-FEE*area.count*c.bit_count()
                count['checked']+=1
                count['wide']+=int(c.bit_count()+1>5)
            chosen=area.active
            area.active=one
            area.revise(narrow,True)
            one=area.active
            area.active=chosen
            trajectory.append([t,origin,old,chosen,one])
            count['different_from_recent']+=int(one!=chosen)
            if old!=chosen:
                count['split' if old.bit_count()<chosen.bit_count() else 'merge']+=1
                before=set(layout(old))
                for g in layout(chosen):
                    if g not in before:
                        count['new']+=1
                        count['cross_initial']+=int(not any((g&b)==g for b in layout(START)))
                        assert area.state[g]==replay(g)
                for name,s in list(live.items()):
                    fresh={}
                    for g in layout(chosen):
                        if g in s:
                            fresh[g]=s[g]
                        elif name=='last8':
                            fresh[g]=replay(g,8)
                        elif name=='reset':
                            fresh[g]=ZERO
                        else:
                            fresh[g]=next(value for k,value in s.items() if g&k)
                    live[name]=fresh
            for item in truth:
                put(item)
        if not area.count:
            for item in data[t+22:t+32]:
                put(item)
            continue
        future=data[t+22:t+32]
        active=area.active
        same=active.bit_count()+1
        # Static equispaced placement conditional on exactly the controller's slot count.
        equal=sum(1<<(D*i//same-1) for i in range(1,same))
        menus={'learned':active,'last_label_only':one,'same_count':equal,'fixed6':START,
               'fixed9':sum(1<<(D*i//9-1) for i in range(1,9)),'fixed12':(1<<M)-1}
        count['windows']+=1
        count['slots']+=same
        count['short_slots']+=one.bit_count()+1
        count['examples']+=len(future)
        for name,s in {**live,**{n:{g:area.state[g] for g in layout(c)} for n,c in menus.items()}}.items():
            for h,v in future:
                count[name]+=int(predicted(next(val for g,val in s.items() if g>>h&1))==v)
        for item in future:
            put(item)
        for g,s in area.materialize().items():
            assert s==replay(g)
            count['check_updates']+=1
    count['unsettled']=len(pending)
    # Check every possible present AND previously undeployed layout from the final ledger.
    for c,v in enumerate(full):
        assert decode(area.history,c)==v
        count['all_layout_checks']+=1
    return count,trajectory


def run():
    oracle=readers(tuple(range(1<<M)))
    rows=[]
    for seed in range(405,417):
        c,t=trial(setup(seed),oracle)
        if seed==405:
            first=t
        rows.append(c)
    sums=sum(rows,Counter())
    models=('learned','last_label_only','same_count','copy','last8','reset','fixed6','fixed9','fixed12')
    acc={n:[c[n]/c['examples'] for c in rows] for n in models}
    report={k:v for k,v in sums.items() if k not in models}
    report.update(fee=FEE,allowed=[MIN_SLOTS,MAX_SLOTS],accuracy={n:[mean(v),stdev(v)] for n,v in acc.items()},
                  slots_observed=sums['slots']/sums['windows'],
                  short_slots_observed=sums['short_slots']/sums['windows'],
                  states=len(BANK),state_updates=[len(z) for z in TOUCH],
                  credit_rows=len(NARROW),predictions_per_ticket=len(BANK),
                  static_queries=sums['settled']*len(NARROW))
    return dict(summary=report,by_seed=acc,first_trace=first)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    import sys
    if len(sys.argv)==3:
        MIN_SLOTS,FEE=map(int,sys.argv[1:])
        if not (1<=MIN_SLOTS<=6 and FEE>=0):
            raise ValueError("expected 1..6 min slots and nonnegative integer fee")
    print(json.dumps(run(),indent=2))
