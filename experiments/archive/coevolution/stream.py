"""Seeded, hand-designed streaming check. No text model. No rewards from a judge.
A date source and a money source share a *specified* two-format protocol.
Do not infer transfer across arbitrary domains from this check.
"""
from collections import Counter, deque
from datetime import date
from decimal import Decimal
from heapq import heappush, heappop
import json
from pathlib import Path
from random import Random
from struct import Struct
import statistics

# Receipt details charged in addition to live memory; Python objects cost extra.
RECEIPT = Struct("<QHbbb")  # task id, version, role, observed source, late action
WINDOW = 32
DELAY = 256
SEED = 4816
PROTOCOL = (15,15,5,5,40,20)
def begin(r):
    # A is an early branch with a certified sign; B crosses zero.
    x = r.choice((-1,1))
    role = r.randrange(2)
    branch = r.choices(("prefer","other","left","right","A","B"), PROTOCOL)[0]
    return x,role,branch

def example(r,fmt,domain):
    if domain=="date":
        a,b=r.sample(range(1,13),2)
        oracle=date(r.randint(2000,2025),a,b)
        return (oracle.strftime("%m/%d/%Y" if fmt==1 else "%d/%m/%Y"),oracle)
    dollars=r.randint(1000,99999)
    cents=r.randint(1,99)
    oracle=Decimal(dollars)+Decimal(cents)/100
    t=f"{oracle:,.2f}"
    return (t if fmt==1 else t.translate(str.maketrans('.,',',.')),oracle)

def parse(t, action, domain):
    if domain=="date":
        a,b,y=map(int,t.split("/"))
        return date(y,a,b) if action==1 else date(y,b,a)
    if action==1:
        return Decimal(t.replace(",",""))
    return Decimal(t.replace(".","").replace(",","."))

def train(n=4096):
    # No outcome available to the encoder until returned by the external queue.
    rng=Random(SEED)
    pending=[]
    ledger={}
    weights=Counter()
    total,peak,late=0,0,0
    version=0
    for now in range(n+DELAY+1):
        if now<n:
            version=now//512
            x,role,a=begin(rng)
            c=rng.choice((-1,1))
            t,truth=example(rng,-x if role==0 else x,"date")
            score=int(parse(t,c,"date")==truth)
            if a=="A":
                ledger[now]=RECEIPT.pack(now,version,role,x,c)
                heappush(pending,(now+rng.randint(1,DELAY),now,score))
                peak=max(peak,len(ledger))
        while pending and pending[0][0]<=now:
            _,task,score=heappop(pending)
            idx,epoch,role,x,c=RECEIPT.unpack(ledger.pop(task))
            assert idx==task
            late+=epoch!=version
            weights[role,x]+=(score-.5)*c
            total+=1
    assert not pending and not ledger
    # At most three authorized symbols. All other early branches abstain.
    table={(role,x):(-x if (-x)*weights[role,x]>0 else 0)
           for role in range(2) for x in (-1,1)}
    free={(r,x):(1 if w>0 else -1 if w<0 else 0) for (r,x),w in weights.items()}
    return (table,free),dict(tasks=n,used=total,peak_live_receipts=peak,
                      packed_bytes_each=RECEIPT.size,peak_packed_bytes=peak*RECEIPT.size,
                      crossed_collection_epoch=late,signature_table=str(table))

def relay(early,table,steps,task):
    # This function cannot inspect the true format, the late payload or reward.
    x,r,a=early
    # All four policies use the same protocol instance for paired scoring.
    # Each carries at most one ternary symbol across a gap.
    cert,free=table
    features=(0, cert[r,x] if a=="A" else 0, free[r,x] if a=="A" else 0, -x if r==0 else x)
    # Only the first policy has no persistent read controller. The final
    # permissive control is an oracle for the synthetic cross-domain mapping.
    rolling=deque([("source",x,r,a)],maxlen=WINDOW)
    del early, x, r, a
    for i in range(steps):
        rolling.append(("other",task+i+1,i))
    assert all(item[0]!="source" for item in rolling)
    return features

def validate(table,n,steps,reverse=False):
    rng=Random(SEED+1)
    results=[]
    for index in range(n):
        early=begin(rng)
        # The ground truth remains on the environment side.
        x,role,_=early
        fmt=(-x if role==0 else x)*(-1 if reverse else 1)
        features=relay(early,table,steps,index)
        t,truth=example(rng,fmt,"amount")
        u=rng.random()
        decisions=tuple(1 if u < (1+b)/2 else -1
                        for b in (features[0],features[1]/4,features[2],features[3]))
        scores=[int(parse(t,c,"amount")==truth) for c in decisions]
        results.append(scores)
    base,derived,free,privileged=map(statistics.mean,zip(*results))
    deltas=[b-a for a,b,c,d in results]
    return dict(tasks=n,intervening_events=steps,base=base,certified=derived,free_fitted=free,
                privileged_format_rule=privileged,paired_difference=statistics.mean(deltas),
                paired_sem=statistics.stdev(deltas)/(n**.5))

def main():
    table,report=train()
    short=validate(table,4096,WINDOW)
    long=validate(table,4096,16384)
    assert short['certified']==long['certified']
    shifted=validate(table,4096,WINDOW,True)
    assert abs(short['paired_difference']+shifted['paired_difference'])<1e-12
    out=dict(seed=SEED,train=report,window=WINDOW,short=short,long=long,
             reversed_format=shifted,expected_gain=.4*.5*.25*.5)
    Path(__file__).with_suffix(".json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(json.dumps(out,indent=2))

if __name__=="__main__":
    main()