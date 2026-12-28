"""Trace first losses. Old questions are used after replay, never in the writer."""
from collections import Counter

import numpy as np

from .learn import signals,train
from .run import ROOT,PRIMARY,REPORTS,corpus,save,read
from .writer import step,decode,HEADER


def timeline(sessions,policy,budget):
    snapshots = []
    state = bytes(HEADER)
    for current in sessions:
        state,_ = step(state,current,policy,budget)
        snapshots.append([r.index for r in decode(state)])
    return snapshots


def profile(game,intake,snapshots):
    """Classify query loss by its first permanently missing required turn."""
    arrival = np.repeat(np.arange(len(intake)),intake)
    at = np.arange(len(intake))[:,None]
    stored = np.zeros((len(intake),len(arrival)),bool)
    for row,ids in zip(stored,snapshots,strict=True):
        row[ids] = True
    if (stored&(arrival>at)).any() or ((stored[1:]&~stored[:-1])&(arrival<=at[:-1])).any():
        raise ValueError("future admission or resurrection")
    lost = (~stored)&(at>=arrival)
    death = np.where(lost.any(0), lost.argmax(0), len(intake))
    history = np.stack([game.value(s) for s in snapshots])
    rows = []
    for col,mask in enumerate(game.required):
        idx, = np.where(mask)
        if game.room[col]<0:
            rows.append(("large",None,None))
            continue
        final_arrival = int(arrival[idx].max())
        first = int(death[idx].min())
        gap = None
        if first<len(intake):
            first_ids = idx[death[idx]==first]
            ages = first-arrival[first_ids]
            gap = int(ages.min())
            state = ("mixed" if min(ages)==0 and max(ages)>0 else
                     "rejected" if min(ages)==0 else "evicted")
        elif history[-1,col]:
            state = "complete"
        else:
            state = "unread"
        if first<final_arrival:
            stage = "lost_before_all_arrive"
        elif first==final_arrival:
            stage = "lost_at_last_arrival"
        elif first<len(intake):
            stage = "lost_after_all_arrive"
        else:
            stage = "kept"
        ever = bool(history[:,col].any())
        lost_read = ever and not history[-1,col]
        recovery = bool(np.any(history[1:,col] & ~history[:-1,col] &
                               np.maximum.accumulate(history[:-1,col])))
        dates = tuple(np.flatnonzero(history[:,col]).tolist())
        rows.append((state,stage,dict(ever=ever,lost_read=lost_read,
                                      lost_read_by_rank=lost_read and state=="unread",
                                      recovered=recovery,dates=dates,
                                      duration=gap if state=="evicted" else None)))
    return rows


def summarize(rows):
    notes = [row[2] for row in rows if row[2] is not None]
    ages = [s["duration"] for s in notes if s["duration"] is not None]
    return dict(status=dict(Counter(r[0] for r in rows)),stage=dict(Counter(r[1] for r in rows if r[1])),
                ages=dict(Counter(ages)),**{k:sum(int(n[k]) for n in notes)
                                            for k in ("ever","lost_read","lost_read_by_rank","recovered")})


def common(left,right,last,delay):
    """Only past simultaneous coverage defines eligibility, never the final result."""
    counts = Counter()
    for a,b in zip(left,right,strict=True):
        if a[2] is None:
            continue
        x,y = (set(t[2]["dates"]) for t in (a,b))
        shared = x & y
        if not shared or min(shared)>last-delay:
            continue
        need = set(range(min(shared),last+1))
        counts.update(n=1,both=int(last in x and last in y),
                      before=int(last in x),after=int(last in y),
                      gain=int(last in y-x),loss=int(last in x-y),
                      uninterrupted_before=int(need<=x),uninterrupted_after=int(need<=y))
    return counts


def main():
    sessions,_,games = corpus()
    stores = read(ROOT/f"archive{PRIMARY}.json")["stores"]
    stats = [signals(sum(groups,[]),game,PRIMARY) for groups,game in zip(sessions,games)]
    methods = ["cite","A","positive","shapley","binary","fifo"]
    histories = {k:[] for k in methods}
    per_group = []
    shared = {k:{j:Counter() for j in (1,2,4,8)} for k in methods}
    for held,episode in enumerate(sessions):
        w = train(stats,[i for i in range(10) if i!=held])
        w["fifo"] = w["cite"]
        summary = {}
        live = {}
        for method in methods:
            saved = timeline(episode,(method,w[method],None,0),PRIMARY)
            if saved[-1]!=stores[method][held]:
                raise ValueError("changed archive")
            rows = profile(games[held],[len(b) for b in episode],saved)
            summary[method] = summarize(rows)
            live[method] = rows
            histories[method].extend(rows)
        for method,bins in shared.items():
            summary[method]["shared"] = {}
            for lag,totals in bins.items():
                partial = common(live["cite"],live[method],len(episode)-1,lag)
                totals.update(partial)
                summary[method]["shared"][lag] = dict(partial)
        per_group.append(summary)
    totals = {m:summarize(rows) for m,rows in histories.items()}
    reference = read(REPORTS/f"dense{PRIMARY}.json")["methods"]
    for method,summary in totals.items():
        row = summary["status"]
        if (row["complete"]!=reference[method]["correct"] or
            row["unread"]!=reference[method]["not_read"] or
            sum(row.get(k,0) for k in ("rejected","evicted","mixed"))!=reference[method]["not_stored"]):
            raise ValueError("coverage changed")
    transitions = {k:dict(Counter(a[0]+"-"+b[0] for a,b in zip(histories["cite"],rows,strict=True)))
                   for k,rows in histories.items()}
    def status(r):
        if r[0]=="large":
            return "large"
        if r[0]=="complete":
            return "kept"
        return "lost" if r[2]["ever"] else "never"
    paired = {k:dict(Counter(status(a)+"-"+status(b)
                             for a,b in zip(histories["cite"],rows,strict=True)))
              for k,rows in histories.items()}
    save(REPORTS/"lifetime.json",dict(totals=totals,transitions=transitions,paired=paired,shared=shared,
                                      folds=per_group))


if __name__=="__main__":
    main()
