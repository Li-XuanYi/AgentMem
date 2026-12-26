"""Discover context keys during a stream. Historical credit follows monotone key maps.
Test harness keeps a separate exhaustive oracle. No previous tickets enter the controller.
"""
from collections import Counter, deque
from functools import lru_cache
import json
import sys
from reconfigure import update, predicted, ZERO
from audit import weights
import numpy as np
from sklearn.datasets import load_digits

PROTECT=True
AGE_ONLY=False
CAP=8
DELAY=2
BATCH=32
# Scores use half points. Charge 0.5 per cut on the *historical* layout.
COST=1

def intervals(d):
    return [(a,b) for b in range(d) for a in range(b+1)]


def cuts(d,mask):
    return [i for i in range(d-1) if mask>>i&1]


def groups(d,mask):
    ends=cuts(d,mask)+[d-1]
    return list(zip([0]+[e+1 for e in ends[:-1]],ends))


@lru_cache(maxsize=10)
def narrow(d):
    return tuple(m for m in range(1<<(d-1)) if m.bit_count()<=4)


@lru_cache(maxsize=1024)
def decoder(d,mask):
    ids=cuts(d,mask)
    return [(sum(1<<ids[i] for i in sub),w) for sub,w in weights(len(ids)+1,2)]


def value(table,d,m):
    return sum(table[a]*w for a,w in decoder(d,m))


def project(phi,mask):
    # In the old coordinate system, two neighbors separate iff their images separate.
    return sum(1<<i for i,(a,b) in enumerate(zip(phi,phi[1:]))
               if (mask>>a)&((1<<(b-a))-1))


def reindex(phi,new_d,state,ledger):
    assert list(phi)==sorted(phi)
    out={}
    for a,b in intervals(new_d):
        pre=[i for i,h in enumerate(phi) if a<=h<=b]
        out[a,b]=state[pre[0],pre[-1]] if pre else ZERO
    fresh={m:ledger[project(phi,m)] for m in narrow(new_d)}
    return out,fresh


def choose(d,active,table):
    candidates=[active]+[active^(1<<j) for j in range(d-1)]
    return max(candidates,key=lambda z:value(table,d,z))


def route(rules,x):
    path=()
    while path in rules:
        dim,flip=rules[path]
        path+=(int(x[dim]>=8)^flip,)
    return path


def propose(keys,truth,xs):
    # Generator sees only the just-settled labeled batch, with no old images.
    # Split gain is the drop in empirical one-class mistakes for this batch.
    proposals=[]
    for leaf in sorted(set(keys)):
        loc=[i for i,k in enumerate(keys) if k==leaf]
        if len(loc)<4:
            continue
        y=truth[loc]
        hist=np.bincount(y,minlength=10)
        right=(xs[loc]>=8).astype(int).T @ np.eye(10,dtype=int)[y]
        size=right.sum(1)
        gain=right.max(1)+(hist-right).max(1)-hist.max()
        gain[(size<2)|(size>len(loc)-2)]=0
        dim=int(gain.argmax())
        if gain[dim]>0:
            proposals.append((int(gain[dim]),leaf,dim,int(size[dim]>len(loc)/2)))
    return sorted(proposals,reverse=True)


class Memory:
    def __init__(self):
        self.rules={}
        self.leaves=[()]
        self.active=0
        self.state={(0,0):ZERO}
        self.history={0:0}
        self.pending=deque()
        self.count=Counter()
        self.version=0
        self.born={}
        self.tested=set()

    def issue(self,xs):
        d=len(self.leaves)
        ids=[self.leaves.index(route(self.rules,x)) for x in xs]
        pred={i:predicted(v) for i,v in self.state.items()}
        self.pending.append((list(range(d)),ids,pred,self.version))
        eq=sum(1<<(d*i//(self.active.bit_count()+1)-1) for i in range(1,self.active.bit_count()+1))
        return [read(pred,ids,d,m) for m in (self.active,eq,(1<<(d-1))-1,0)]

    def rescale(self,phi,leaves,new_active):
        old=self.active
        assert project(phi,new_active)==old
        self.state,self.history=reindex(phi,len(leaves),self.state,self.history)
        self.leaves=leaves
        self.active=new_active
        self.version+=1
        for to_now,_,_,_ in self.pending:
            to_now[:]=[phi[i] for i in to_now]

    def adapt(self,props):
        d=len(self.leaves)
        changes=[]
        if d==CAP and props:
            eligible=[]
            gain=value(self.history,d,self.active)
            for j in range(d-1):
                a,b=self.leaves[j:j+2]
                if a[:-1]!=b[:-1] or self.active>>j&1:
                    continue
                if PROTECT and a[:-1] not in self.tested:
                    continue
                if AGE_ONLY and self.count['settled']-self.born[a[:-1]][1]<=DELAY:
                    continue
                benefit=value(self.history,d,self.active|(1<<j))-gain
                if benefit<=0 and any(p[1] not in (a,b) for p in props):
                    eligible.append((benefit,j))
            if not eligible:
                return changes
            _,j=min(eligible)
            a,b=self.leaves[j:j+2]
            props=[p for p in props if p[1] not in (a,b)]
            leaves=self.leaves[:j]+[a[:-1]]+self.leaves[j+2:]
            self.count['retired_without_witness']+=int(a[:-1] not in self.tested)
            self.count['retired_before_maturity']+=int(self.count['settled']-self.born[a[:-1]][1]<=DELAY)
            del self.born[a[:-1]]
            self.tested.discard(a[:-1])
            del self.rules[a[:-1]]
            phi=[i-int(i>j) for i in range(d)]
            mask=sum(1<<(i-int(i>j)) for i in cuts(d,self.active))
            self.rescale(phi,leaves,mask)
            changes.append(phi)
            self.count['retire']+=1
            d-=1
        if props and d<CAP:
            _,leaf,dim,flip=props[0]
            j=self.leaves.index(leaf)
            self.rules[leaf]=(dim,flip)
            leaves=self.leaves[:j]+[leaf+(0,),leaf+(1,)]+self.leaves[j+1:]
            phi=[i+int(i>j) for i in range(d)]
            mask=sum(1<<(i+int(i>=j)) for i in cuts(d,self.active))
            self.rescale(phi,leaves,mask)
            changes.append(phi)
            self.born[leaf]=(self.version,self.count['settled'])
            self.count['birth']+=1
        assert len(self.rules)+1==len(self.leaves)<=CAP
        return changes

    def settle(self,xs,truth):
        to_now,ids,pred,version=self.pending.popleft()
        d=len(self.leaves)
        self.count['settled']+=1
        self.count['changed_vocabulary']+=int(version!=self.version)
        rows={m:score(pred,ids,len(to_now),m,truth) for m in narrow(len(to_now))}
        self.count['narrow_scores']+=len(rows)
        for m in narrow(d):
            self.history[m]+=rows[project(to_now,m)]
        # A newly offered distinction has earned a test only when the delayed
        # batch used a new-side key and its *unpriced* score differs across the cut.
        observed={to_now[i] for i in ids}
        for j,(a,b) in enumerate(zip(self.leaves,self.leaves[1:])):
            if a[:-1]!=b[:-1] or j+1 not in observed:
                continue
            parent=a[:-1]
            if version<self.born[parent][0] or parent in self.tested:
                continue
            left=project(to_now,self.active)
            right=project(to_now,self.active^(1<<j))
            first=value(rows,len(to_now),left)+COST*left.bit_count()
            second=value(rows,len(to_now),right)+COST*right.bit_count()
            if first!=second:
                self.tested.add(parent)
                self.count['witnessed']+=1
        old=self.active
        self.active=choose(d,old,self.history)
        self.count['split']+=int(old.bit_count()<self.active.bit_count())
        self.count['merge']+=int(old.bit_count()>self.active.bit_count())
        props=propose([route(self.rules,x) for x in xs],truth,xs)
        changes=self.adapt(props)
        # These labels become writes *now*, under the new router.
        writes=[]
        for x,y in zip(xs,truth):
            i=self.leaves.index(route(self.rules,x))
            writes.append((i,int(y)))
            for a,b in self.state:
                if a<=i<=b:
                    self.state[a,b]=update(self.state[a,b],int(y))
        return changes,writes


def read(pred,ids,d,mask):
    out=[pred[a,b] for a,b in groups(d,mask) for _ in range(a,b+1)]
    return np.array([out[i] for i in ids])


def score(pred,ids,d,mask,truth):
    hit=read(pred,ids,d,mask)==truth
    return int(2*hit.sum()+4*(hit[::2]&hit[1::2]).sum()-COST*mask.bit_count())


def oracle_map(phi,mask,d):
    # Independent reference: assign each historical index its current block ID.
    owner=[j for j,(a,b) in enumerate(groups(d,mask)) for _ in range(a,b+1)]
    group=[owner[i] for i in phi]
    out=0
    for j in range(len(group)-1):
        if group[j]!=group[j+1]:
            out|=1<<j
    return out


def test(x,y,seed):
    mem=Memory()
    pending=deque()
    oracle=[]
    events=[]
    count=Counter()
    trace=[]
    order=np.random.default_rng(seed).permutation(len(y))
    for t in range(0,len(order)-BATCH+1,BATCH):
        at=order[t:t+BATCH]
        xs,truth=x[at],y[at]
        outs=mem.issue(xs)
        _,ids,pred,_=mem.pending[-1]
        d=len(mem.leaves)
        # Exhaustive diagnostic truth is never returned to the controller.
        ticket=[score(pred,ids,d,m,truth) for m in range(1<<(d-1))]
        pending.append((xs,truth,list(range(d)),ticket))
        for name,out in zip(('adaptive','equal_slots','all_keys_independent','single'),outs):
            count[name]+=int((out==truth).sum())
        count['tests']+=BATCH
        count['total_slots']+=mem.active.bit_count()+1
        count['windows']+=1
        if len(pending)<=DELAY:
            continue
        ox,oy,path,rewards=pending.popleft()
        oracle.append((path,rewards))
        changes,writes=mem.settle(ox,oy)
        for phi in changes:
            for _,_,path,_ in pending:
                path[:]=[phi[i] for i in path]
            for path,_ in oracle:
                path[:]=[phi[i] for i in path]
            events=[(phi[i],v) for i,v in events]
        events.extend(writes)
        d=len(mem.leaves)
        trace.append([d,mem.active.bit_count()+1])
        # Exhaustive end-of-stream replay, plus one evolving challenge per step.
        last=t+2*BATCH>len(order)
        masks=range(1<<(d-1)) if last else [mem.active]
        for m in masks:
            full=sum(row[oracle_map(path,m,d)] for path,row in oracle)
            assert full==value(mem.history,d,m)
            count['credit_checks']+=1
        tests=list(mem.state) if last else [((t//BATCH)%d,d-1)]
        for a,b in tests:
            replay=ZERO
            for i,v in events:
                if a<=i<=b:
                    replay=update(replay,v)
            assert replay==mem.state[a,b]
            count['state_checks']+=1
    count.update(mem.count)
    count['unsettled']=len(pending)
    return count,trace


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    if len(sys.argv)>1:
        if sys.argv[1:] not in (['--unguarded'],['--age']):
            raise ValueError('options: --unguarded or --age')
        PROTECT=False
        AGE_ONLY=sys.argv[1]=='--age'
    x,y=load_digits(return_X_y=True)
    rows=[]
    for seed in range(405,417):
        row,trace=test(x,y,seed)
        if not rows:
            example=trace
        rows.append(row)
    c=sum(rows,Counter())
    print(json.dumps(dict(summary=c,accuracy={k:c[k]/c['tests'] for k in
                      ('adaptive','equal_slots','all_keys_independent','single')},
                    average_slots=c['total_slots']/c['windows'],cap=CAP,protect=PROTECT,age_only=AGE_ONLY,
                    first_seed_keys_and_slots=example,by_seed=rows),indent=2))
