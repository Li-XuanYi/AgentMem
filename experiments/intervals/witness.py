"""Trace a selected delayed rank reversal with the exact final read positions."""
from functools import lru_cache
import numpy as np

from . import writer
from .learn import fit_fold,signals
from .run import PRIMARY,ROOT,REPORTS,corpus,read,save


def readout(state,rank,gold):
    ids = [t.index for t in writer.decode(state)]
    # Sort directly on the physical survivors, independently of Game.value.
    order = sorted(ids,key=lambda i:(-rank[i],i))
    return dict(bytes=len(state),top=order[:5],rank=order.index(gold)+1 if gold in ids else None,
                ahead=[int(i) for i in order if rank[i]>rank[gold] or
                       (rank[i]==rank[gold] and i<gold)])


def case():
    sessions,scores,games = corpus()
    group,idx,q = 4,19,174
    episode = sessions[group]
    game = games[group]
    reference, = [c for c in read(REPORTS/"reversals.json")[group]
                  if c["added"]==434 and c["dropped"]==427 and c["series"][0]["session"]==idx]
    stats = [signals(sum(s,[]),g,PRIMARY) for s,g in zip(sessions,games)]
    original = writer.describe
    try:
        writer.describe = lru_cache(maxsize=8000)(original)
        policies,_ = fit_fold(sessions,games,stats,group,PRIMARY)
    finally:
        writer.describe = original
    policy = policies["C"]
    before = bytes(writer.HEADER)
    for session in episode[:idx]:
        before,_ = writer.step(before,session,policy,PRIMARY)
    current,(live,keep,outs,slack,_) = writer.step(before,episode[idx],policy,PRIMARY)
    provisional = set(live.ids[keep])
    if 427 not in provisional or 434 not in live.ids[outs]:
        raise ValueError("exchange not available")
    def emit(selected):
        return current[:writer.HEADER]+b"".join(row.serialize() for row in live.turns
                                               if row.index in selected)
    left,right = emit(provisional),emit((provisional-{427})|{434})
    rows = []
    for expected in reference["series"]:
        t = expected["session"]
        if t>idx:
            left,_ = writer.step(left,episode[t],policy,PRIMARY)
            right,_ = writer.step(right,episode[t],policy,PRIMARY)
        a,b = [[t.index for t in writer.decode(state)] for state in (left,right)]
        if max(len(left),len(right))>PRIMARY:
            raise ValueError("store overflow")
        if t>=22 and ({427,434}&(set(a)|set(b))):
            raise AssertionError("initial records still present")
        def direct(ids):
            values = scores[group][:,ids]
            top = np.asarray(ids)[np.argsort(-values,kind="stable")[:,:5]]
            return np.asarray([bool(mask.sum()==mask[picks].sum())
                               for mask,picks in zip(game.required,top,strict=True)])
        x,y = direct(a),direct(b)
        actual = dict(session=t,delta=int(y.sum()-x.sum()),plus=np.flatnonzero(y&~x).tolist(),
                      minus=np.flatnonzero(x&~y).tolist(),only_skip=sorted(set(a)-set(b)),
                      only_edit=sorted(set(b)-set(a)))
        if actual!=expected:
            raise ValueError("reversal not reproduced")
        rows.append(dict(expected,skip_bytes=len(left),edit_bytes=len(right),
                         skip_hits=int(x.sum()),edit_hits=int(y.sum())))
    rank = scores[group][q]
    gold, = np.flatnonzero(game.required[q]).tolist()
    skip,edit = (readout(s,rank,gold) for s in (left,right))
    if gold!=668 or sum(episode,[])[gold].session!=28 or not skip["rank"]<=5<edit["rank"]:
        raise ValueError("incorrect witness")
    different = set(skip["ahead"])^set(edit["ahead"])
    if different!={299,376}:
        raise ValueError("unexpected blockers")
    keys = sorted(set(skip["ahead"])|set(edit["ahead"])|{gold})
    save(REPORTS/"witness.json",dict(group=group,question=q,gold=gold,arrives=28,series=rows,
                                    skip=skip,edit=edit,scores={i:float(rank[i]) for i in keys}))


if __name__=="__main__":
    case()
