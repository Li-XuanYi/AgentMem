"""Executable ring memory. A slot is any circular interval of context keys.
Only the metric harness reads the original stream for comparisons.
"""
from collections import Counter
from functools import lru_cache
from statistics import mean,stdev
import json
from audit import local,union
from reconfigure import setup,update,ZERO,predicted,audit_score,classify

D=12
KMIN,KMAX=6,9
ALL=(1<<D)-1
INITIAL=sum(1<<h for h in range(0,D,2))


def arc(x,y,d=D):
    result=0
    for j in range((y-x)%d or d):
        result|=1<<((x+j)%d)
    return result


def carrier(d):
    return tuple(sorted({arc(x,y,d) for x in range(d) for y in range(d)}))


BANK=carrier(D)
INDEX={h:[g for g in BANK if g>>h&1] for h in range(D)}


@lru_cache(maxsize=None)
def layout(cuts):
    starts=[i for i in range(D) if cuts>>i&1]
    return tuple(arc(i,j) for i,j in zip(starts,starts[1:]+starts[:1]))


@lru_cache(maxsize=None)
def programs(cuts):
    rows={}
    for h in range(D):
        separated=cuts|(1<<h)
        if not (KMIN<= (cuts^(1<<h)).bit_count() <=KMAX):
            continue
        seq=layout(separated)
        p=next(i for i,g in enumerate(seq) if g>>h&1)
        a,b=seq[p-1],seq[p]
        outside=tuple(seq[(p+j)%len(seq)] for j in range(1,len(seq)-1))
        assert union((a,b)+outside)==ALL
        sign=-1 if cuts>>h&1 else 1
        rule=local(a,b,outside,2)
        assert all(g in BANK for row in rule for g in row)
        rows[h]=(sign,rule,local(a,b,outside,1))
    return rows


def check_binding():
    # A bit lower bound witness. Each arc receives a distinct payload if and
    # only if its two ends wrote and neither outside neighbour invalidated.
    out=[]
    for d in range(4,16):
        bank={g:(-1,0) for g in carrier(d)}
        want={}
        for i in range(d):
            for length in range(2,d):
                j=(i+length-1)%d
                block=1+len(want)
                label=block*101+7
                g=arc(i,(j+1)%d,d)
                want[g]=label
                for key,act in ((i,'open'),((i-1)%d,'cancel'),((j+1)%d,'cancel'),(j,'end')):
                    for group,(tag,prev) in bank.items():
                        if group>>key&1:
                            if act=='open':
                                bank[group]=(block,prev)
                            elif act=='cancel':
                                bank[group]=(-1,prev)
                            elif tag==block:
                                bank[group]=(-1,label)
        assert len(want)==d*(d-2)
        assert all(v==want.get(g,0) for g,(_,v) in bank.items())
        out.append([d,len(bank),len(want)])
    return out


def trial(data):
    live={g:ZERO for g in BANK}
    trace=[] # only for the verification / last-8 baselines
    cuts=INITIAL
    copies={name:{g:ZERO for g in layout(cuts)} for name in ('reset','copy','last8')}
    fixed={'fixed6':layout(INITIAL),'fixed9':layout(INITIAL|2|32|512),
           'fixed12':layout(ALL)}
    stats=Counter()
    detail=[]
    def write(event):
        key,y=event
        for g in INDEX[key]:
            live[g]=update(live[g],y)
        for state in copies.values():
            for g in state:
                if g>>key&1:
                    state[g]=update(state[g],y)
        trace.append(event)
    def replay(g,last=None):
        s=ZERO
        for h,y in (trace if last==None else trace[-last:]):
            if g>>h&1:
                s=update(s,y)
        return s
    for item in data[:48]:
        write(item)
    for t in range(48,len(data)-33,32):
        proposals=programs(cuts)
        rows={row for _,rule,_ in proposals.values() for row in rule}
        assert max(map(len,rows))<=5
        ticket={g:predicted(s) for g,s in live.items()}
        # The answer arrives after six more external writes. Only predictions
        # made at the time of the read are used to settle the scores.
        tests=data[t:t+16]
        for e in data[t+16:t+22]:
            write(e)
        future=data[t+22:t+32]
        values={row:audit_score(ticket,row,tests) for row in rows}
        stats['tasks']+=1
        stats['narrow_score_calls']+=len(values)
        stats['calls_no_cache']+=sum(len(p[1]) for p in proposals.values())
        stats['peak_calls']=max(stats['peak_calls'],len(values))
        stats['peak_ticket']=max(stats['peak_ticket'],len({g for row in rows for g in row}))
        stats['wide_calls_if_allowed']+=1+len(proposals)
        reference=audit_score(ticket,layout(cuts),tests)
        gains={-1:0}
        wrong_gains={-1:0}
        for key,(sign,rule,wrong) in proposals.items():
            signed=sum(w*values[row] for row,w in rule.items())
            est=sign*(signed-3)
            true=audit_score(ticket,layout(cuts^(1<<key)),tests)-reference-3*sign
            assert est==true
            approx=sign*(sum(w*audit_score(ticket,row,tests) for row,w in wrong.items())-3)
            stats['basis_errors']+=int(approx!=true)
            stats['checked']+=1
            gains[key]=est
            wrong_gains[key]=approx
        win=max(gains,key=gains.get)
        stats['wrong_choices']+=int(max(wrong_gains,key=wrong_gains.get)!=win)
        if win!=-1:
            stats['merge' if (cuts>>win)&1 else 'split']+=1
            cuts^=1<<win
            for name,state in list(copies.items()):
                fresh={}
                for g in layout(cuts):
                    if g in state:
                        fresh[g]=state[g]
                    else:
                        if name=='copy':
                            fresh[g]=next(v for k,v in state.items() if k&g)
                        elif name=='last8':
                            fresh[g]=replay(g,8)
                        else:
                            fresh[g]=ZERO
                        if name=='reset':
                            stats['new']+=1
                            assert live[g]==replay(g)
                            stats['cross_pair']+=int(sum(bool(g&(3<<(2*i))) for i in range(6))>=2)
                copies[name]=fresh
        detail.append([t,cuts,win,gains[win]])
        stats['slots']+=len(layout(cuts))
        stats['items']+=len(future)
        pred={g:predicted(s) for g,s in live.items()}
        for name,row in dict(fixed,ring=layout(cuts)).items():
            stats[name]+=sum(classify(pred,row,future))
        for name,state in copies.items():
            stats[name]+=sum(classify({g:predicted(s) for g,s in state.items()},tuple(state),future))
        for e in tests+future:
            write(e)
        for g in layout(cuts):
            assert live[g]==replay(g)
            stats['continued_checks']+=1
    return stats,detail


def run():
    allstats=[]
    for seed in range(405,417):
        stats,moves=trial(setup(seed))
        allstats.append(stats)
        if seed==405:
            sample=moves
    totals=sum(allstats,Counter())
    names=('ring','copy','last8','reset','fixed6','fixed9','fixed12')
    acc={k:[s[k]/s['items'] for s in allstats] for k in names}
    report=dict(totals)
    report.update(mean_slots=totals['slots']/totals['tasks'],
                  max_reads=max(a['peak_calls'] for a in allstats),
                  max_ticket=max(a['peak_ticket'] for a in allstats),
                  bank=len(BANK),updates_per_event=len(INDEX[0]))
    report.pop('peak_calls')
    report.pop('peak_ticket')
    report['acc']={k:[mean(a),stdev(a)] for k,a in acc.items()}
    return dict(summary=report,seeds=acc,first_trajectory=sample,binding_checks=check_binding())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(run(),indent=2))
