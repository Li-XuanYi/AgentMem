"""Post hoc paired test. Can we augment a fixed replay witness without losing a win?"""
import json
from time import perf_counter

from .fixed import PLANNERS
from .audit import OUTPUT, score
from experiments.obligations import game


def retune(label, planner, initial, keep, attempts=4000, seed=52):
    import numpy as np
    from .construct import Search
    before = perf_counter()
    policy, paths = planner()
    rows, scripts, ids, names, blocks = game.cut(paths, 7)
    search = Search(rows, blocks, 8)
    search.codes = np.asarray(initial["codes"])
    search.program = np.asarray(initial["layers"])
    good = search.target == search.prefix(7)[0]
    protected = good.copy()
    rng = np.random.default_rng(seed)
    changes = []
    for i in range(attempts):
        if good.all():
            break
        j = rng.choice(np.flatnonzero(~good))
        prev = search.codes, search.program
        search.codes, search.program = search.proposal(j, good, rng, np.zeros_like(good))
        better = search.target == search.prefix(7)[0]
        assert better[j]
        if (better[good].all() if keep else better.sum() >= good.sum()):
            if better.sum() > good.sum():
                changes.append([i, ids[j], int(better.sum())])
            good = better
        else:
            search.codes, search.program = prev
    seconds = round(perf_counter()-before,4)
    program = dict(codes=search.codes.tolist(), layers=search.program.tolist())
    first = score(label,policy,paths,"reference",7,initial,8)
    last = score(label,policy,paths,"repair",7,program,8)
    a, b = (int(row["mask"],16) for row in (first,last))
    assert first["wins"]==protected.sum() and last["wins"]==good.sum()
    assert not keep or (a & b) == a
    return dict(program=program, score=last, repaired=(b & ~a).bit_count(),
                harmed=(a & ~b).bit_count(), changes=changes, seconds=seconds)


if __name__=="__main__":
    old=json.loads((OUTPUT/"fixed.json").read_text("utf8"))
    out={}
    for label,planner in PLANNERS.items():
        out[label]={}
        for keep in (True,False):
            v = retune(label,planner,old[label]["program"],keep)
            out[label]["protect" if keep else "count"] = v
            print(label,keep,v["score"]["wins"],v["score"]["exact"],v["repaired"],v["harmed"])
    (OUTPUT/"repair.json").write_text(json.dumps(out)+"\n","utf8")
