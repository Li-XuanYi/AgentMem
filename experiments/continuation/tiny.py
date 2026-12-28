"""Exact small-room reference, independent of the continuation relaxation."""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import minigrid
from minigrid.core.world_object import Ball, Key
from minigrid.envs.babyai.core import verifier as v
from minigrid.envs.babyai.core.roomgrid_level import RoomGridLevel

from experiments.loops.optimal import key


@dataclass(frozen=True)
class Case:
    # Start facing east with a blue ball B immediately north. F turns to B
    # and back. S waits. The common action first faces the red key A.
    green: tuple = ()
    targets: tuple = ("green",)
    extra_blue: tuple = ()
    size: int = 5


CASES = {
    "on_route": Case(((2, 1),)),
    "detour": Case(((3, 3),)),
    "shared_first": Case(((3, 1),)),
    "same_step": Case(targets=("blue",)),
    "overlap": Case(((2, 1), (3, 1)), targets=(None, "blue")),
    "two_targets": Case(((2, 1), (2, 3)), targets=("green", "blue")),
    "move_b": Case(((2, 4),), extra_blue=((2, 3),), size=6),
}


class Tiny(RoomGridLevel):
    def gen_mission(self):
        c = self.case
        self.agent_pos, self.agent_dir = (1, 2), 0
        self.put_obj(Key("red"), 3, 2)
        for pos in ((1, 1), *c.extra_blue):
            self.put_obj(Ball("blue"), *pos)
        for pos in c.green:
            self.put_obj(Ball("green"), *pos)

        def visit(kind, color):
            return v.GoToInstr(v.ObjDesc(kind, color))

        first = v.AndInstr(visit("key", "red"), visit("ball", "blue"))
        goals = [visit("ball", color) for color in c.targets]
        last = goals[0] if len(goals) == 1 else v.AndInstr(*goals)
        self.instrs = v.BeforeInstr(first, last)


def pair(name):
    """Replay the two prefixes in fresh environments, returning F, S."""
    if v.use_done_actions:
        raise RuntimeError("Unset BABYAI_DONE_ACTIONS for this experiment")
    c = CASES[name]
    worlds, signatures = [], []
    for active in (True, False):
        w = Tiny(room_size=c.size, num_rows=1, num_cols=1)
        w.case = c
        w.reset(seed=0)
        acts = w.actions
        prefix = (acts.left, acts.right) if active else (acts.done, acts.done)
        first = w.instrs.instr_a
        for action in (*prefix, acts.forward):
            assert first.a_done != "success"
            obs, reward, done, timed, _ = w.step(action)
            assert not (reward or done or timed)
        assert w.carrying is None and first.a_done == "success"
        assert (first.b_done == "success") == active
        assert (w.instrs.a_done == "success") == active
        last = w.instrs.instr_b
        if isinstance(last, v.AndInstr):
            assert "success" not in (last.a_done, last.b_done)
        signatures.append((tuple(w.agent_pos), w.agent_dir, w.grid.encode().tobytes(),
                           w.step_count, w.mission, obs["image"].tobytes()))
        worlds.append(w)
    assert signatures[0] == signatures[1]
    return tuple(worlds)


def _start(w):
    # Keep the original references through serialization for stable IDs,
    # including duplicate objects and descriptors cached across pickups.
    return w, (None,) + tuple(obj for obj in w.grid.grid if obj is not None)


def _state(branch):
    # A finished arm is replaced by its first success time. Two live states
    # with different costs already paid in the dead arm must stay distinct.
    return tuple(arm if isinstance(arm, int) else key(*arm) for arm in branch)


def _replay(worlds, best):
    """Check a minimizing word, stopping each native run at its first hit."""
    assert max(best["times"]) == len(best["path"])
    for world, stop in zip(worlds, best["times"], strict=True):
        w = pickle.loads(pickle.dumps(world, 5))
        for t, action in enumerate(best["path"][:stop], 1):
            _, reward, done, timed, _ = w.step(action)
            assert done == (reward > 0) == (t == stop)
            assert not timed or done


def _search(worlds, actions=range(7)):
    """Breadth first by actual steps. Each live arm pays one per edge."""
    branch = list(map(_start, worlds))
    layer = {_state(branch): (pickle.dumps(branch, 5), (), set())}
    seen = set()
    best = None
    widths = []
    while layer:
        depth = len(widths) + 1
        widths.append(len(layer))
        seen.update(layer)
        following = {}
        for blob, prefix, first in layer.values():
            for action in actions:
                branch = pickle.loads(blob)
                for side, arm in enumerate(branch):
                    if isinstance(arm, int):
                        continue
                    _, reward, done, timed, _ = arm[0].step(action)
                    if reward > 0:
                        assert done
                        branch[side] = depth
                    elif done or timed:
                        break
                else:
                    path = prefix + (action,)
                    starts = first or {action}
                    if all(isinstance(arm, int) for arm in branch):
                        cost = sum(branch)
                        if best is None or cost < best["cost"]:
                            best = dict(cost=cost, path=path, times=branch, first=set())
                        if cost == best["cost"]:
                            best["first"].update(starts)
                        continue
                    # A live arm cannot succeed before the next native step.
                    bound = sum(a if isinstance(a, int) else depth + 1 for a in branch)
                    if best is not None and bound > best["cost"]:
                        continue
                    state = _state(branch)
                    if state in seen:
                        continue
                    if state not in following:
                        following[state] = (pickle.dumps(branch, 5), path, set())
                    following[state][2].update(starts)
        # An earlier arrival at the same state with the same paid costs
        # has more remaining time and strictly improves all live arms.
        layer = following
    assert best is not None
    best["first"] = sorted(best["first"])
    best["expanded_per_depth"] = widths
    _replay(worlds, best)
    return best


def solve(f, s):
    assert f.action_space.n == s.action_space.n == 7
    separate_f = _search([f])
    separate_s = _search([s])
    joint = _search([f, s])
    df, ds, j = separate_f["cost"], separate_s["cost"], joint["cost"]
    assert j >= df + ds
    return dict(dF=df, dS=ds, J=j, I=(j - df - ds) / 2,
                F=separate_f, S=separate_s, joint=joint)


def main():
    cases = {}
    for name in CASES:
        f, s = pair(name)
        result = solve(f, s)
        if name in ("same_step", "overlap"):
            # B and every remaining predicate must be satisfied on the
            # very same step, even when C itself is a conjunction.
            for action in result["S"]["path"][:-1]:
                s.step(action)
            assert s.instrs.instr_a.b_done != "success"
            assert s.step(result["S"]["path"][-1])[1] > 0
        if name == "move_b":
            static = _search([s], [a for a in range(7) if a != s.actions.pickup])
            assert result["dS"] < static["cost"]
            result["S_without_pickup"] = static
        cases[name] = dict(mission=f.mission, **result)
        print(name, result["dF"], result["dS"], result["J"], result["I"], flush=True)
    assert cases["on_route"]["I"] == 0 < cases["detour"]["I"]
    assert cases["on_route"]["joint"]["times"][0] < cases["on_route"]["joint"]["times"][1]
    shared = cases["shared_first"]
    assert shared["I"] > 0 and set(shared["F"]["first"]).intersection(shared["S"]["first"])
    assert cases["same_step"]["dF"] == cases["same_step"]["dS"]
    assert cases["overlap"]["dF"] == cases["overlap"]["dS"]
    out = Path(__file__).parent / "results" / "tiny.json"
    out.parent.mkdir(exist_ok=True)
    data = dict(minigrid=minigrid.__version__, actions=list(range(7)), cases=cases)
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
