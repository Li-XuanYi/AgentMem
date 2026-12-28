"""Post hoc local upper bounds. True-label edits are diagnostic only."""
from collections import Counter
from functools import lru_cache

import numpy as np

from . import writer
from .learn import fit_fold,signals
from .run import PRIMARY, ROOT, REPORTS, corpus, read, save


def bank(state):
    return np.array([r.index for r in writer.decode(state)],int)


def checkpoints(game,live,keep,outs,remaining,changes):
    """All branches start from the same provisional C archive."""
    i,j,_,_,_ = writer.options(live,keep,outs,remaining,PRIMARY)
    if len(i)==0:
        return None
    add,drop,residual,_,_ = game.exchanges(live.ids[keep],live.ids[outs])
    single = np.r_[0.,add[i]+drop[j]]
    truth = single+np.r_[0.,residual[i,j]]
    tied = truth[single==single.max()]
    if len(changes)>1:
        raise ValueError("one change required")
    chosen = 0
    if changes:
        a,b = changes[0]
        (position,) = np.flatnonzero((i==a)&(j==b))
        chosen = int(position)+1
    picks = dict(skip=0, learned=chosen, first=int(single.argmax()), exact=int(truth.argmax()))
    candidates = {}
    for tag,position in picks.items():
        selected = keep.copy()
        if position:
            k = position-1
            selected[j[k]] = outs[i[k]]
        candidates[tag] = np.sort(selected)
    return candidates,dict(best=int(truth.max()),upper_first=int(tied.max()),
                           lower_first=int(tied.min()),strict=int(truth.max()>tied.max()),
                           tied=int(len(tied)>1))


def delta(totals,base,here,tail_base,tail):
    plus,minus = here&~base,base&~here
    last_plus,last_minus = tail&~tail_base,tail_base&~tail
    totals.update(repaired=int(plus.sum()),lost=int(minus.sum()),
                  final_repaired=int(last_plus.sum()),final_lost=int(last_minus.sum()),
                  positive=int(here.sum()>base.sum()),final_positive=int(tail.sum()>tail_base.sum()),
                  negative=int(here.sum()<base.sum()),final_negative=int(tail.sum()<tail_base.sum()),
                  gain_survives=int((plus&last_plus).sum()),damage_survives=int((minus&last_minus).sum()),
                  same_final_answers=int(np.array_equal(tail,tail_base)))


def reversal(episode,game,policy,index,base,edit):
    """Keep numeric addresses and coverage changes without releasing the dialogue."""
    before,after = set(bank(base)),set(bank(edit))
    added, = after-before
    dropped, = before-after
    series = []
    for t in range(index,len(episode)):
        if t!=index:
            base,_ = writer.step(base,episode[t],policy,PRIMARY)
            edit,_ = writer.step(edit,episode[t],policy,PRIMARY)
        a,b = bank(base),bank(edit)
        x,y = game.value(a),game.value(b)
        series.append(dict(session=t,delta=int(y.sum()-x.sum()),
                           plus=np.flatnonzero(y&~x).tolist(),minus=np.flatnonzero(x&~y).tolist(),
                           only_skip=np.setdiff1d(a,b).tolist(),only_edit=np.setdiff1d(b,a).tolist()))
    if series[0]["delta"]<=0 or series[-1]["delta"]>=0:
        raise AssertionError("reversal changed in replay")
    by_query = {}
    for label,ids in (("repaired",series[0]["plus"]),("damaged",series[-1]["minus"])):
        by_query[label] = {int(q):np.flatnonzero(game.required[q]).tolist() for q in ids}
    return dict(added=int(added),dropped=int(dropped),support=by_query,series=series)


def compare(episode,game,policy,expected,traces):
    current = bytes(writer.HEADER)
    totals = {k:Counter() for k in ("bounds","learned","first","exact")}
    finals = {}
    # Memoize pure computations in the offline audit, never in the deployed archive.
    def finish(index,state):
        key = (index,state)
        if key in finals:
            return finals[key]
        if index==len(episode):
            value = game.value(bank(state))
        else:
            nxt,_ = writer.step(state,episode[index],policy,PRIMARY)
            value = finish(index+1,nxt)
        finals[key] = value
        return value

    for index,session in enumerate(episode):
        current,record = writer.step(current,session,policy,PRIMARY)
        live,keep,outs,remaining,changes = record
        if not len(outs):
            continue
        planned = checkpoints(game,*record)
        if planned is None:
            continue
        alternatives,info = planned
        totals["bounds"].update(info)
        totals["bounds"].update(boundaries=1)
        observed,branches = {},{}
        for name,positions in alternatives.items():
            state = (current[:writer.HEADER]+
                     b"".join(live.turns[p].serialize() for p in positions))
            if len(state)>PRIMARY or (name=="learned" and state!=current):
                raise ValueError("illegal counterfactual")
            observed[name] = game.value(bank(state)),finish(index+1,state)
            branches[name] = state
        base,tail_base = observed["skip"]
        if observed["exact"][1].sum()<tail_base.sum():
            traces.append(reversal(episode,game,policy,index,branches["skip"],branches["exact"]))
        for name in ("learned","first","exact"):
            here,tail = observed[name]
            delta(totals[name],base,here,tail_base,tail)
    if bank(current).tolist()!=expected:
        raise ValueError("replay drift")
    return totals


def main():
    sessions,_,games = corpus()
    data = read(ROOT/f"archive{PRIMARY}.json")
    stats = [signals(sum(s,[]),g,PRIMARY) for s,g in zip(sessions,games)]
    folds,traces = [],[]
    original = writer.describe
    try:
        writer.describe = lru_cache(maxsize=8000)(original)
        for held,game in enumerate(games):
            policies,_ = fit_fold(sessions,games,stats,held,PRIMARY)
            traces.append([])
            fold = compare(sessions[held],game,policies["C"],data["stores"]["C"][held],traces[-1])
            folds.append(fold)
            print(held,"replayed",flush=True)
    finally:
        writer.describe = original
    totals = {k:Counter() for k in folds[0]}
    for fold in folds:
        for k,v in fold.items():
            totals[k].update(v)
    save(REPORTS/"replay.json",dict(totals=totals,folds=folds))
    save(REPORTS/"reversals.json",traces)


if __name__=="__main__":
    main()
