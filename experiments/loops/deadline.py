"""Post-hoc exact search on the two longest strict observation matches."""
from collections import defaultdict, deque
from contextlib import redirect_stdout
import json
import os

from minigrid.core.constants import DIR_TO_VEC

from .collect import OUT, SETS, save
from .optimal import overlap, replay, search
from .world import parse, setup, v


def lower(w):
    """Optimistically walk through all objects except walls.

    At handoff A is done. B requires facing a static starting location of
    a ball/box, and C requires facing a door. B is active until fulfilled.
    Its first matching object cannot be removed or moved without first
    facing it. C is immovable. Only the evaluator uses this bound.
    """
    root = w.instrs
    first = parse(root)
    last = root.instr_b if isinstance(root, v.BeforeInstr) else root.instr_a
    assert first.a_done == "success" and isinstance(first.instr_b, v.GoToInstr)
    assert isinstance(last, v.GoToInstr) and last.desc.type == "door"
    assert first.instr_b.desc.type in ("ball", "box") and w.carrying is None
    b_cells = set(map(tuple, first.instr_b.desc.obj_poss))
    c_cells = set(map(tuple, last.desc.obj_poss))
    for desc in (first.instr_b.desc, last.desc):
        assert set(map(tuple, desc.obj_poss)) == {tuple(o.cur_pos) for o in desc.obj_set}
        assert all(w.grid.get(*o.cur_pos) is o for o in desc.obj_set)
    assert b_cells and c_cells and not b_cells.intersection(c_cells)
    assert tuple(w.front_pos) not in b_cells | c_cells

    walk = {(x, y) for x in range(w.width) for y in range(w.height)
            if not (o := w.grid.get(x, y)) or o.type != "wall"}
    reverse, dist, todo = defaultdict(list), {}, deque()
    for x, y in walk:
        for d, (dx, dy) in enumerate(DIR_TO_VEC):
            front = int(x+dx), int(y+dy)
            for owed in (False, True):
                start = x, y, d, owed
                if not owed and front in c_cells:
                    dist[start] = 0
                    todo.append(start)
                need = owed and front not in b_cells
                for xx, yy, dd in ((x, y, (d+1)%4), (x, y, (d-1)%4), (*front, d)):
                    if (xx, yy) in walk:
                        reverse[xx, yy, dd, need].append(start)
    while todo:
        pos = todo.popleft()
        for prev in reverse[pos]:
            if prev not in dist:
                dist[prev] = dist[pos]+1
                todo.append(prev)

    def estimate(state):
        pending = parse(state.instrs).b_done != "success"
        return dist.get((*state.agent_pos, state.agent_dir, pending), 0)
    return estimate


def inspect(split):
    records = json.loads((OUT / (split + "_audit.json")).read_text(encoding="utf8"))["cases"]
    case = max((r for r in records if r["strict"]), key=lambda r: r["gap"])
    env = setup(SETS[split][0])
    cut, seed = case["cut"], case["seed"]
    evidence, ids = {}, []
    for arm, mode in (("active", "_skip"), ("sham", "_keep")):
        trace = case["actions"][arm+mode]
        prefix = trace[:cut]
        # On GoToSeq the optimistic wall distance is attained. Search only
        # that layer. The search must find an actual native path to certify it.
        replay(env, seed, prefix)
        optimistic = lower(env.unwrapped)(env.unwrapped)
        cap = optimistic if split == "visit" else len(trace)-cut
        sig, result = search(env, seed, prefix, cap, relax=lower)
        result["expert_remaining"] = len(trace)-cut
        result["optimistic"] = optimistic
        result["expert_steps"] = 0  # prefix and bound from existing runs
        evidence[arm] = result
        ids.append(sig)
    assert ids[0] == ids[1]
    common = overlap(evidence["active"], evidence["sham"])
    longest = common[0]
    visits = []
    for arm in ("active", "sham"):
        r = evidence[arm]
        r["next"] = sorted({int(p[len(longest)]) for p in r["optimal_suffixes"]
                            if p.startswith(longest) and len(p)>len(longest)})
        _, signature, _ = replay(env, seed, r["prefix"]+longest, len(longest)==r["optimal_remaining"])
        visits.append(signature)
    assert visits[0] == visits[1]
    assert set(evidence["active"]["next"]).isdisjoint(evidence["sham"]["next"])
    env.close()
    forced = bool(evidence["active"]["next"] and evidence["sham"]["next"])
    return dict(seed=seed, mission=case["mission"], cut=cut, gap=case["gap"], forced=forced,
                shared=longest, all_longest=common, extended_gap=case["gap"]+len(longest),
                **evidence)


if __name__ == "__main__":
    for split in ("visit", "boss"):
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            result = inspect(split)
        save(split + "_deadline", result)
        print(split, result["seed"], result["extended_gap"], [
            (result[k]["first"], result[k]["optimal_remaining"], result[k]["next"],
             len(result[k]["optimal_suffixes"])) for k in ("active", "sham")], flush=True)
