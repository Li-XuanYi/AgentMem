"""Exploratory repair. Keep correct executions, reopen a local window at each loss."""
from itertools import combinations
from random import Random
from time import perf_counter

from experiments.obligations.core import indices
from .sat import decode


def wins(rows, blocks, program):
    good = set()
    for i,b in enumerate(blocks):
        for j in indices(b):
            z, left = program["codes"][i], dict(rows[j])
            for layer in program["layers"]:
                a, *succ = layer[z]
                if a not in left:
                    break
                z = succ[left.pop(a)]
            if not left:
                good.add(j)
    return good


def repair_model(rows, blocks, k):
    from pysat.formula import IDPool
    pool, clauses = IDPool(), []
    var = pool.id
    def choose(v, guard=()):
        clauses.append(list(guard) + list(v))
        clauses.extend([-a,-b] for a,b in combinations(v,2))

    h = len(rows[0])
    state, action, move = {}, {}, {}
    owner = {j:i for i,b in enumerate(blocks) for j in indices(b)}
    labels = sorted(set().union(*rows))
    for t in range(h):
        for c in range(k):
            action[t,c] = {a:var(("a",t,c,a)) for a in labels}
            choose(action[t,c].values())
            if t+1 < h:
                for r in range(3):
                    move[t,c,r] = [var(("m",t,c,r,z)) for z in range(k)]
                    choose(move[t,c,r])
    active = [var(("active",j)) for j in range(len(rows))]
    for j,row in enumerate(rows):
        keep = active[j]
        for t in range(h):
            state[t,j] = [var(("s",t,j if t else owner[j],c)) for c in range(k)]
            choose(state[t,j], [-keep] if t else [])
            if t:
                for x in state[t,j]:
                    clauses.append([-x,keep])
        picks = [{a:var(("p",t,j,a)) for a in sorted(row)} for t in range(h)]
        for a in row:
            choose([p[a] for p in picks], [-keep])
        for t,pick in enumerate(picks):
            choose(pick.values(), [-keep])
            reply = [var(("r",t,j,r)) for r in range(3)]
            if t+1 < h:
                choose(reply, [-keep])
                for a,v in pick.items():
                    clauses.append([-v,reply[row[a]]])
            for c,x in enumerate(state[t,j]):
                for a,y in action[t,c].items():
                    clauses.append([-keep,-x,-y]+([pick[a]] if a in row else []))
                    if a in row:
                        clauses.append([-x,-pick[a],y])
                if t+1 < h:
                    for r,p in enumerate(reply):
                        for m,z in zip(move[t,c,r],state[t+1,j]):
                            clauses.append([-keep,-x,-p,-m,z])
                            clauses.append([-x,-p,-z,m])
    return (clauses,state,action,move), active


def improve(rows, blocks, initial, seed=51, width=2, budget=300, passes=1, backend="minisat22"):
    from pysat.solvers import Solver
    rng = Random(seed)
    t0 = perf_counter()
    k, h = len(initial["layers"][0]), len(rows[0])
    data, alive = repair_model(rows, blocks, k)
    clauses, state, action, move = data
    program, good = initial, wins(rows, blocks, initial)
    score = len(good)
    calls = 0
    with Solver(name=backend, bootstrap_with=clauses) as sat:
        for _ in range(passes):
            for offset in range(h-width+1):
                lo = (h-width-offset) if _ % 2 == 0 else offset
                targets = sorted(set(range(len(rows))) - good)
                rng.shuffle(targets)
                for j in targets:
                    if j in good:
                        continue
                    factors, locked = [], []
                    for t,layer in enumerate(program["layers"]):
                        for c,(a,*succ) in enumerate(layer):
                            block = []
                            if a in action[t,c]:
                                block.append(action[t,c][a])
                            if t < h-1:
                                block.extend(move[t,c,r][x] for r,x in enumerate(succ))
                            factors.extend(block)
                            if not lo <= t < lo+width:
                                locked.extend(block)
                    phases = factors + [state[0,next(indices(b))][z]
                                         for b,z in zip(blocks,program["codes"])]
                    sat.set_phases(phases + [-a for a in alive])
                    sat.conf_budget(budget)
                    calls += 1
                    ok = sat.solve_limited(assumptions=locked+[alive[i] for i in sorted(good | {j})])
                    if ok:
                        p = decode(sat.get_model(), data, blocks, h, k)
                        improved = wins(rows, blocks, p)
                        assert good | {j} <= improved
                        program, good = p, improved
        efforts = sat.accum_stats()["conflicts"]
    return dict(start=score, wins=len(good), calls=calls, conflicts=efforts, seed=seed,
                seconds=round(perf_counter()-t0,3), program=program)
