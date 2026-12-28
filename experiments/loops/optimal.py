"""Offline, train-only shortest successes over all seven native actions.

Breadth-first search through the first successful layer. Every edge is a full
env.step on an independent serialized copy. We merge *within one history* by
the entire transition-relevant state, unioning all shortest prefixes at ties.
A longer path to an identical state cannot be optimal: time only reduces the
remaining horizon and positive success reward. No automated policy sees this
oracle; it has the full map, object identities and verifier state.
"""
import csv
import os
import pickle
from collections import deque
from functools import cache

from minigrid.core.constants import DIR_TO_VEC
from minigrid.envs.babyai.core import verifier as v

from .collect import OUT, save
from .world import SMALL, physical, run, setup


def progress(instr, ids):
    if isinstance(instr, v.SeqInstr):
        return (instr.a_done, instr.b_done, progress(instr.instr_a, ids),
                progress(instr.instr_b, ids))
    # Descriptors' bindings never change after reset. Their cached positions
    # can differ from the real ones (updated on drop only).
    positions = tuple(tuple(map(tuple, d.obj_poss)) for d in vars(instr).values()
                      if isinstance(d, v.ObjDesc))
    return (instr.lastStepMatch, ids[getattr(instr, "preCarrying", None)], positions)


def key(env, objects):
    # Stable IDs from reset survive cloning, even for destroyed empty boxes.
    # The tested grids contain no spawning objects or stochastic transitions.
    w = env.unwrapped
    ids = {obj: i for i, obj in enumerate(objects)}
    return (tuple(w.agent_pos), w.agent_dir, ids[w.carrying],
            tuple(map(ids.__getitem__, w.grid.grid)),
            tuple((tuple(o.cur_pos), o.encode()) for o in objects
                  if o is not None and o.type != "wall"), progress(w.instrs, ids))


def outstanding(instr):
    if isinstance(instr, v.SeqInstr):
        if instr.a_done != "success":
            yield from outstanding(instr.instr_a)
        if instr.b_done != "success":
            yield from outstanding(instr.instr_b)
    else:
        yield instr


def lower_bound(w):
    """Relax to reaching mandatory objects in any order through all nonwalls.

    Before picking up a required object (also the movable part of put-next),
    some matching object must have been faced at its current location, even if
    moved before that clause activates. Count one pickup per disjoint group.
    Already carried objects cost zero. Ignore drops, goto and all obstacles
    except walls. An open clause requires facing a bound door and toggling.
    """
    walk = {(x, y) for x in range(w.width) for y in range(w.height)
            if not (o := w.grid.get(x, y)) or o.type != "wall"}
    directions = [tuple(map(int, d)) for d in DIR_TO_VEC]

    @cache
    def distance(pose):
        dist = {pose: 0}
        queue = deque([pose])
        while queue:
            x, y, d = p = queue.popleft()
            dx, dy = directions[d]
            for q in ((x, y, (d+1) % 4), (x, y, (d-1) % 4), (x+dx, y+dy, d)):
                if q[:2] in walk and q not in dist:
                    dist[q] = dist[p]+1
                    queue.append(q)
        return dist

    @cache
    def route(pose, groups):
        if not groups:
            return 0
        best = float("inf")
        for i, cells in enumerate(groups):
            for x, y in cells:
                for d, (dx, dy) in enumerate(directions):
                    q = x-dx, y-dy, d
                    if q in distance(pose):
                        best = min(best, distance(pose)[q]+1
                                   + route(q, groups[:i]+groups[i+1:]))
        return best

    def bound(state):
        groups, used = [], set()
        for instr in outstanding(state.instrs):
            if isinstance(instr, v.PutNextInstr):
                targets = instr.desc_move.obj_set
            elif isinstance(instr, (v.PickupInstr, v.OpenInstr)):
                targets = instr.desc.obj_set
            else:
                continue
            if state.carrying in targets or used.intersection(targets):
                continue
            used.update(targets)
            groups.append(tuple(tuple(o.cur_pos) for o in targets))
        return route((*state.agent_pos, state.agent_dir), tuple(groups))

    return bound


def replay(env, seed, actions, success=False):
    obs, _ = env.reset(seed=seed)
    w = env.unwrapped
    objects = (None,) + tuple(o for o in w.grid.grid if o is not None)
    assert all(o.type in {"key", "ball", "wall", "box", "door"}
               and o.contains is None for o in objects[1:])
    for i, act in enumerate(actions, 1):
        obs, reward, done, timed, _ = env.step(int(act))
        assert not timed and done == (success and i == len(actions))
    assert (reward > 0) == success
    ids = {id(o): i for i, o in enumerate(objects)}
    return objects, physical(w, obs["image"], ids), float(reward)


def search(env, seed, prefix, limit, *, prune=True, relax=lower_bound):
    objects, signature, _ = replay(env, seed, prefix)
    bound = relax(env.unwrapped)
    start = key(env, objects)
    layer = {start: (pickle.dumps((env, objects), 5), {""})}
    seen, wins, widths = set(), set(), []
    assert env.action_space.n == 7
    for depth in range(1, limit+1):
        widths.append(len(layer))
        seen.update(layer)
        following = {}
        for blob, paths in layer.values():
            for act in range(7):
                branch, items = pickle.loads(blob)
                _, reward, done, timed, _ = branch.step(act)
                if reward > 0:
                    assert done
                    wins.update(p+str(act) for p in paths)
                if done or timed or wins or depth == limit:
                    continue
                state = key(branch, items)
                if state in seen:
                    continue
                if state not in following:
                    if prune and depth + bound(branch.unwrapped) > limit:
                        continue
                    following[state] = (pickle.dumps((branch, items), 5), set())
                following[state][1].update(p+str(act) for p in paths)
        if wins:
            break
        layer = following
    assert wins
    for path in sorted(wins):
        assert len(path) == depth
        _, _, reward = replay(env, seed, prefix + path, success=True)
    return signature, dict(prefix=prefix, expert_remaining=limit, optimal_remaining=depth,
                           reward=reward, first=sorted({int(p[0]) for p in wins}),
                           optimal_suffixes=sorted(wins), expanded_per_depth=widths,
                           search_steps=7*sum(widths), expert_steps=len(prefix)+limit,
                           replay_steps=len(prefix)+(len(prefix)+depth)*len(wins))


def overlap(active, sham):
    shared = [""]
    for n in range(1, min(active["optimal_remaining"], sham["optimal_remaining"])+1):
        left, right = ({p[:n] for p in arm["optimal_suffixes"]} for arm in (active, sham))
        if not left.intersection(right):
            break
        shared = sorted(left.intersection(right))
    return shared


def audit(env, row):
    seed = int(row["seed"])
    assert 550000 <= seed < 556144 and row["isolated"] == row["same"] == "True"
    moment, gap = int(row["moment"]), int(row["gap"])
    cut = moment + 2 + gap
    evidence = dict(seed=seed, gap=gap, cut=cut, moment=moment)
    signatures = []
    for history, moves, decision in (("active", (3, 4), "skip"), ("sham", (6, 6), "keep")):
        record = run(env, seed, skip=decision == "skip", probe=(moment, moves))
        assert record.cut == cut and record.reward > 0 and not record.error
        assert len(record.actions) == int(row[history+"_"+decision+"_steps"])
        prefix = "".join(map(str, record.actions[:cut]))
        signature, result = search(env, seed, prefix, len(record.actions)-cut)
        signatures.append((signature, record.signature, record.original))
        evidence[history] = result
    a, s = evidence["active"], evidence["sham"]
    assert signatures[0] == signatures[1]
    assert a["prefix"][:moment] == s["prefix"][:moment]
    assert a["prefix"][moment+2:] == s["prefix"][moment+2:]
    shared = overlap(a, s)
    evidence.update(disjoint=set(a["first"]).isdisjoint(s["first"]),
                    longest_shared_optimal_prefixes=shared, shared_steps=len(shared[0]),
                    mission=env.unwrapped.mission, max_steps=env.unwrapped.max_steps)
    return evidence


def verify_and_save(results, n_flips):
    """Repeat the longest disjoint case without the optimistic distance filter."""
    case = max((r for r in results if r["disjoint"]), key=lambda r: r["gap"])
    env = setup(SMALL)
    check = {}
    for arm in ("active", "sham"):
        expected = case[arm]
        _, result = search(env, case["seed"], expected["prefix"],
                           expected["expert_remaining"], prune=False)
        for field in ("optimal_remaining", "first", "optimal_suffixes", "reward"):
            assert result[field] == expected[field]
        # The prefix came from the first pass. No extra expert run.
        result["expert_steps"] = 0
        check[arm] = result
    env.close()
    check["seed"] = case["seed"]
    costs = {key: sum(r[arm][key] for r in [*results, check] for arm in ("active", "sham"))
             for key in ("search_steps", "expert_steps", "replay_steps")}
    save("train_optimal", dict(level=SMALL, train_flips=n_flips, costs=costs,
                               selection="lift flips with <=20 remaining sham keep steps",
                               disjoint=sum(r["disjoint"] for r in results), trials=results,
                               without_distance_pruning=check))


def main():
    if not __debug__ or os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Run with assertions enabled and PYTHONHASHSEED=0")
    with (OUT / "train_pairs.csv").open(encoding="utf8") as f:
        flips = [r for r in csv.DictReader(f) if r["flip"] == "True"]
    rows = [r for r in flips if r["op"] == "lift" and
            int(r["sham_keep_steps"])-int(r["moment"])-2-int(r["gap"]) <= 20]
    env = setup(SMALL)
    results = []
    for row in sorted(rows, key=lambda r: int(r["gap"])):
        trial = audit(env, row)
        results.append(trial)
        print(trial["seed"], trial["disjoint"], trial["shared_steps"], flush=True)
    env.close()
    verify_and_save(results, len(flips))


if __name__ == "__main__":
    main()
