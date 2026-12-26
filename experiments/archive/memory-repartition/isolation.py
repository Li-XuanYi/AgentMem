"""Two-process isolation check. Only the harness sees raw history and oracle tables.
The collector exits before the layout and future writes are chosen.
"""
import json
from random import Random
import subprocess
import sys
import os
import numpy as np
from archive import D,M,BANK,layout,WorkArea,NARROW,decode,ZERO,update
from itertools import combinations


def score(table,mask):
    p=layout(mask)
    return sum(table[str(g)] for g in p)+sum(table[str(a)+'-'+str(b)] for a,b in combinations(p,2))


def collect():
    data=json.load(sys.stdin)
    state=WorkArea()
    for h,y in data['past']:
        state.put(h,y)
    for f in data['scores']:
        state.settle(np.asarray([score(f,c) for c in NARROW],dtype=np.int64))
    print(json.dumps([list(state.state.values()),state.history.tolist()]))


def consume():
    (content,ledger),q,new=json.load(sys.stdin)
    assert len(content)==len(BANK) and len(ledger)==len(NARROW)
    m=dict(zip(BANK,map(tuple,content)))
    # No old data or scores in the input. A known query cost can be subtracted later.
    before=[decode(ledger,c) for c in range(1<<M)]
    live={g:m[g] for g in layout(q)}
    for key,value in new:
        for g in live:
            if g>>key&1:
                live[g]=update(live[g],value)
    print(json.dumps([before,live]))


def invoke(mode,data):
    p=subprocess.run([sys.executable,'-B',os.path.abspath(__file__),mode],
                     input=json.dumps(data),capture_output=True,encoding='utf8')
    if p.returncode:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


def test():
    rng=Random(23761)
    scores=[]
    for t in range(8):
        f={str(g):rng.randint(-9,9) for g in BANK}
        f.update({str(a)+'-'+str(b):rng.randint(-8,8)
                  for a in BANK for b in BANK if a<b and not (a&b)})
        scores.append(f)
    past=[(rng.randrange(D),rng.randrange(10)) for _ in range(8192)]
    capsule=invoke('collect',{'past':past,'scores':scores})
    # The collector process is gone. Select a wide, never-audited layout now.
    q=rng.choice([c for c in range(1<<M) if c.bit_count()==8])
    new=[(rng.randrange(D),rng.randrange(10)) for _ in range(57)]
    answers,final=invoke('consume',[capsule,q,new])
    oracle=[sum(score(f,c) for f in scores) for c in range(1<<M)]
    assert answers==oracle
    def replay(g):
        s=ZERO
        for h,v in past+new:
            if g>>h&1:
                s=update(s,v)
        return list(s)
    assert {str(g):replay(g) for g in layout(q)}==final
    return dict(collector_exited_before_selection=True,past=len(past),later=len(new),
                credit_rows=len(capsule[1]),states=len(capsule[0]),
                capsule_json_bytes=len(json.dumps(capsule).encode('utf8')),
                layouts_checked=len(answers),previously_unqueried=len(answers)-len(NARROW),
                live_slots=len(final),credit_mismatches=0,continuation_mismatches=0)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Assertions required")
    if len(sys.argv)==1:
        print(json.dumps(test(),indent=2))
    elif sys.argv[1]=='collect':
        collect()
    elif sys.argv[1]=='consume':
        consume()
