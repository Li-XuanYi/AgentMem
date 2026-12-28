"""Best exact replay of original winning action strings at the midpoint."""
import json
from pathlib import Path

from . import expert, game, native
from .core import Oracle, indices
from .deploy import emit
from .run import evaluate

K = 8


def relax(rows, scripts, mask, depth=0):
    """Give the writer the true world. Split capacity on actions, reuse on replies."""
    if depth == len(scripts[0]):
        return [0] + [mask.bit_count()] * K
    result = [0] * (K+1)
    for a in sorted({scripts[i][depth] for i in indices(mask)}):
        score = [0] * (K+1)
        for clue in range(3):
            child = sum(1 << i for i in indices(mask)
                        if scripts[i][depth] == a and rows[i][a] == clue)
            if child:
                option = relax(rows, scripts, child, depth+1)
                score = [x+y for x, y in zip(score, option)]
        result = [max(result[k-j] + score[j] for j in range(k+1)) for k in range(K+1)]
    return result


def color(oracle, blocks, slots, threshold):
    """Tie every protected row at the same public history to one encoder decision."""
    from pysat.solvers import Minisat22
    from pysat.card import CardEnc
    mask = sum(blocks)
    n = len(oracle.rows)
    owner = {i: h for h, b in enumerate(blocks) for i in indices(b)}

    def var(i, j):
        return n + 1 + owner[i]*slots + j

    with Minisat22() as sat:
        for h, b in enumerate(blocks):
            i = next(indices(b))
            sat.add_clause([var(i, j) for j in range(min(h+1, slots))])
            for t in indices(b):
                for u in indices(oracle.conflicts[t] & mask):
                    if t < u:
                        for j in range(slots):
                            sat.add_clause([-(t+1), -(u+1), -var(t, j), -var(u, j)])
        sat.append_formula(CardEnc.atleast(lits=[i+1 for i in indices(mask)], bound=threshold,
                                          top_id=n+len(blocks)*slots))
        if not sat.solve():
            return None
        # Pin a deterministic witness. Equal-cardinality solutions can have
        # different losses and returns on the other layouts.
        chosen = set()
        for i in indices(mask):
            if sat.solve(assumptions=[i+1]):
                sat.add_clause([i+1])
                chosen.add(i+1)
            else:
                sat.add_clause([-(i+1)])
        for b in blocks:
            i = next(indices(b))
            for j in range(slots):
                if sat.solve(assumptions=[var(i, j)]):
                    chosen.add(var(i, j))
                    sat.add_clause([var(i, j)])
                    break
        bins = [0] * slots
        for i in indices(mask):
            if i+1 in chosen:
                bins[next(j for j in range(slots) if var(i, j) in chosen)] |= 1 << i
        return [g for g in bins if g]


def optimize(rows, scripts, blocks):
    oracle = Oracle(rows, scripts)
    groups = [[] for _ in range(K+1)]
    gaps = []
    for a in sorted({s[0] for s in scripts}):
        subset = [b for b in blocks if scripts[next(indices(b))][0] == a]
        assert all(scripts[i][0] == a for i in indices(sum(subset)))
        cap = relax(rows, scripts, sum(subset))
        profiles = [[]]
        for k in range(1, K+1):
            if cap[k] == sum(profiles[-1]).bit_count():
                profiles.append(profiles[-1])
                continue
            for t in range(cap[k], 0, -1):
                g = color(oracle, subset, k, t)
                if g:
                    assert sum(g).bit_count() == t
                    if t < cap[k]:
                        gaps.append((a, k, cap[k], t))
                    profiles.append(g)
                    break
        groups = [max((groups[k-j] + profiles[j] for j in range(k+1)),
                      key=lambda g: sum(g).bit_count()) for k in range(K+1)]
    return groups, gaps


def run(planner):
    policy, paths = planner()
    rows, scripts, worlds, names, blocks = game.cut(paths, 7)
    oracle = Oracle(rows, scripts)
    bound = relax(rows, scripts, sum(blocks))
    groups, gaps = optimize(rows, scripts, blocks)
    records = []
    for k, bins in enumerate(groups[1:], 1):
        mapping = [next((j for j, g in enumerate(bins) if g & b), 0) for b in blocks]
        assert len(bins) <= k and sum(bins).bit_count() <= bound[k]
        assert all(b & sum(bins) == b & bins[mapping[i]] for i, b in enumerate(blocks))
        program = emit(policy, 7, dict(zip(names, mapping)), [oracle.tree(g, "fixed") for g in bins])
        scores, episodes = evaluate(program, native.corpus(), set(worlds))
        identical = sum(episodes[i][0] == paths[i][0] for i in worlds)
        assert identical == sum(bins).bit_count()
        assert all(episodes[worlds[i]][0] == paths[worlds[i]][0] for i in indices(sum(bins)))
        records.append(dict(k=k, identical=identical, upper=bound[k], masks=list(map(hex, bins)),
                            mapping=mapping, **scores))
    return dict(profiles_below_relaxation=gaps, records=records)


if __name__ == "__main__":
    data = {label: run(planner) for label, planner in
            (("registered", game.baseline), ("optimum", expert.baseline))}
    for label, result in data.items():
        print(label, result["profiles_below_relaxation"])
        print([(r["identical"], r["upper"], r["success"]) for r in result["records"]])
    (Path(__file__).parent / "results/replay.json").write_text(json.dumps(data, indent=2)+"\n", "utf8")
