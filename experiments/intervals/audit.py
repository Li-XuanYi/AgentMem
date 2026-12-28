"""Post hoc diagnostics. The observer does not return information to the writer."""
from collections import Counter
import numpy as np

from experiments.fragment_index.data import read,save
from .writer import Live, capacity, options, run
from .learn import signals, fit_fold
from .run import corpus,PRIMARY,ROOT,REPORTS


def exposure(game, live, keep, outs, slack, changes, budget, counts):
    if not len(outs):
        return
    ii,jj,_,_,_ = options(live,keep,outs,slack,budget)
    if not len(ii):
        return
    inside,out = live.ids[keep],live.ids[outs]
    initial = game.value(inside)
    missing,over = game.state(inside)
    add,drop,delta,rescue,damage = game.exchanges(inside,out)
    net = add[:,None]+drop[None,:]+delta
    joint = 0
    # Count query-boundaries, without multiplicity from interchangeable blockers.
    for row in np.where((missing==1)&(over==1))[0]:
        a = game.required[row,out]
        b = game.blockers[row,inside]
        joint += int(np.any(a[ii]&b[jj]))
    counts.update(boundaries=1,pairs=len(ii),rescues=int(rescue[ii,jj].sum()),
                  joint_questions=joint,any_joint=int(joint>0),opportunity=int(net[ii,jj].max()>0),
                  positive_pairs=int((net[ii,jj]>0).sum()),selected=len(changes),
                  silent_pairs=int(((net[ii,jj]>0)&(add[ii]==0)&(drop[jj]==0)).sum()),
                  interaction_pairs=int((delta[ii,jj]!=0).sum()),
                  best_net=max(0,int(net[ii,jj].max())))
    updated = inside.copy()
    total = 0
    all_positive = True
    for i,j in changes:
        updated[j] = out[i]
        total += int(net[i,j])
        all_positive &= net[i,j]>0
        counts.update(captured=int(rescue[i,j]),positive=int(net[i,j]>0),
                      silent_captured=int(net[i,j]>0 and add[i]==drop[j]==0),
                      redundant_harm=int(damage[i,j]))
    after = game.value(updated)
    actual = int(after.sum()-initial.sum())
    counts.update(estimated_from_singles=total,actual=actual,
                  repaired=int((after&~initial).sum()),lost=int((initial&~after).sum()),
                  multi=int(len(changes)>1),conflict=int(actual!=total),
                  reversal=int(len(changes)>1 and all_positive and actual<0))
    if len(changes)<=1 and actual!=total:
        raise AssertionError("single-exchange prediction differs")


def perform():
    sessions,scores,games = corpus()
    data = read(ROOT/f"archive{PRIMARY}.json")
    stats = [signals(sum(groups,[]),game,PRIMARY) for groups,game in zip(sessions,games)]
    all_counts = []
    for held,game in enumerate(games):
        policies,_ = fit_fold(sessions,games,stats,held,PRIMARY)
        def observer(live,keep,outs,slack,changes):
            exposure(game,live,keep,outs,slack,changes,PRIMARY,counts)
        per = {}
        for name in ("C","add","direct","batch","shuffle","cite"):
            counts = Counter()
            ids, _ = run(sessions[held],policies[name],PRIMARY,observer)
            if ids!=data["stores"][name][held]:
                raise ValueError("historical rerun differed")
            per[name] = dict(counts)
        # Generous diagnostic. Permit a swap with ANY discarded historical turn.
        bank = Live(sum(sessions[held],[]))
        keep = np.array(ids)
        outs = np.setdiff1d(bank.ids,keep)
        counts = Counter()
        slack = capacity(PRIMARY)-bank.sizes[keep].sum()
        exposure(game,bank,keep,outs,slack,[],PRIMARY,counts)
        miss,over = game.state(keep)
        counts.update(missing_one_blocked_one=int(((miss==1)&(over==1)).sum()))
        per["offline_final"] = dict(counts)
        all_counts.append(per)
        print(held,"verified",flush=True)
    totals = {}
    for name in all_counts[0]:
        total = Counter()
        for row in all_counts:
            total.update(row[name])
        totals[name] = dict(total)
    save(REPORTS/"opportunities.json",dict(totals=totals,folds=all_counts))


if __name__=="__main__":
    perform()
