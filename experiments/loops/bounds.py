"""Independent lower bound at a late divergence, without the search state key."""
from collections import deque
import json

from minigrid.core.constants import DIR_TO_VEC

from .collect import OUT, save
from .optimal import replay
from .world import LARGE, setup, physical


def optimistic(w, need_ball, first):
    """Only walls block movement. Neither an item nor a door slows the path."""
    b, c, walls = set(), set(), set()
    for i in range(w.width):
        for j in range(w.height):
            item = w.grid.get(i, j)
            if not item:
                continue
            if item.type == "wall":
                walls.add((i, j))
            if (item.type, item.color) == ("ball", "red"):
                b.add((i, j))
            if (item.type, item.color) == ("door", "yellow"):
                c.add((i, j))
    assert b == {(5, 5), (19, 1)} and c == {(15, 7)}
    assert all(w.grid.get(*p).contains is None for p in b)
    directions = tuple((int(x), int(y)) for x, y in DIR_TO_VEC)

    def after(x, y, d, need, act):
        dx, dy = directions[d]
        if act == 0:
            d = (d-1) % 4
        if act == 1:
            d = (d+1) % 4
        if act == 2 and (x+dx, y+dy) not in walls:
            x += dx
            y += dy
        u, v = directions[d]
        return x, y, d, need and (x+u, y+v) not in b

    root = (*map(int, w.agent_pos), int(w.agent_dir), need_ball)
    todo = deque([(after(*root, first), 1)])
    visited = set()
    while todo:
        state, n = todo.popleft()
        if state in visited:
            continue
        visited.add(state)
        x, y, d, need = state
        dx, dy = directions[d]
        if not need and (x+dx, y+dy) in c:
            return n
        for act in range(3):
            todo.append((after(*state, act), n+1))
    raise AssertionError("no relaxed path")


def main():
    proof = json.loads((OUT / "boss_deadline.json").read_text(encoding="utf8"))
    env = setup(LARGE)
    assert proof["seed"] == 560088 and proof["forced"]
    sequences, observations, results = [], [], {}
    for arm in ("active", "sham"):
        data = proof[arm]
        path = data["prefix"] + proof["shared"]
        assert len(path) == 273
        sequences.append(path)
        obs, _ = env.reset(seed=560088)
        w = env.unwrapped
        assert obs["mission"] == "pick up the grey key and go to a red ball, then go to the yellow door"
        index = {id(o): i for i, o in enumerate(w.grid.grid) if o}
        frames = []
        for i, a in enumerate(path, 1):
            obs, reward, done, timed, _ = env.step(int(a))
            assert not reward and not done and not timed
            if i >= 99:
                frames.append(physical(w, obs["image"], index))
        observations.append(frames)
        assert tuple(w.agent_pos) == (6, 5) and w.agent_dir == 3
        assert w.carrying.type == "box" and w.carrying.color == "red"
        assert w.instrs.instr_a.a_done == "success"
        assert (w.instrs.instr_a.b_done == "success") == (arm == "active")
        bounds = [optimistic(w, arm == "sham", action) for action in range(7)]
        suffix = next(s[len(proof["shared"]):] for s in data["optimal_suffixes"]
                      if s.startswith(proof["shared"]))
        assert len(suffix) == min(bounds)
        assert [i for i, cost in enumerate(bounds) if cost == min(bounds)] == [int(suffix[0])]
        for i, a in enumerate(suffix, 1):
            obs, reward, done, timed, _ = env.step(int(a))
            assert not timed and done == (i == len(suffix))
        assert reward > 0
        results[arm] = dict(lower_bounds=bounds, witness=suffix, reward=reward)
    # The same 24-action plan attains the lower bound for a blind controller.
    common = results["sham"]["witness"]
    scores = [replay(env, 560088, prefix + common, True)[2] for prefix in sequences]
    assert scores[0] == scores[1]
    lower = min((x+y)/2 for x, y in zip(results["active"]["lower_bounds"],
                                        results["sham"]["lower_bounds"]))
    informed = sum(len(s["witness"]) for s in results.values())/2
    assert lower == len(common) == 24 and informed == 23
    env.close()
    assert sequences[0][:97] == sequences[1][:97] and sequences[0][99:] == sequences[1][99:]
    assert observations[0] == observations[1] and len(observations[0]) == 175
    out = dict(seed=proof["seed"], same_transitions=174, identical_frames=175,
               histories=sequences, results=results, common=common, common_scores=scores,
               blind_steps=lower, informed_steps=informed)
    save("boss_bounds", out)
    print(results)


if __name__ == "__main__":
    main()
