"""Post-registration checks on the measured flips. No training or policy decisions."""
from contextlib import redirect_stdout
import csv
import os
import sys

from .collect import OUT, SETS, save
from .world import parse, physical, run, setup, v


def replay(env, seed, record):
    """Execute only the recorded action tape on a fresh native instance."""
    obs, _ = env.reset(seed=seed)
    w = env.unwrapped
    first = parse(w.instrs)
    last = w.instrs.instr_a if isinstance(w.instrs, v.AfterInstr) else w.instrs.instr_b
    ix = {id(o): j for j, o in enumerate(w.grid.grid) if o}
    observed, credited = [], {}
    for t, a in enumerate(record.actions, 1):
        obs, reward, done, timeout, _ = env.step(int(a))
        if t <= record.cut:
            observed.append((physical(w, obs["image"], ix), obs["mission"], obs["direction"]))
        for key, obj, attr in (("a", first, "a_done"), ("b", first, "b_done"),
                               ("c1", last, "a_done"), ("c2", last, "b_done")):
            if getattr(obj, attr, None) == "success":
                credited.setdefault(key, t)
        if reward > 0:
            credited["done"] = t
        if done or timeout:
            assert len(record.actions) == t and reward == record.reward
            break
    else:
        raise AssertionError("action tape ended before native termination")
    return observed, credited


def check(env, row):
    seed = int(row["seed"])
    obs, _ = env.reset(seed=seed)
    e = run(env, seed, screen=True)
    key = (row["op"], row["same"] == "True")
    moment, moves = e.opportunities[key]
    assert moment == int(row["moment"])
    tapes, ticks, seen = {}, {}, {}
    for history, seq in (("active", moves), ("sham", (env.unwrapped.actions.done,) * 2)):
        for name in ("skip", "keep"):
            arm = history + "_" + name
            r = run(env, seed, probe=(moment, seq), skip=name == "skip")
            assert r.reward == float(row[arm + "_reward"])
            assert len(r.actions) == int(row[arm + "_steps"])
            assert r.cut - moment - 2 == int(row["gap"])
            frames, ticks[arm] = replay(env, seed, r)
            seen[arm] = frames[moment+1:]
            tapes[arm] = "".join(map(str, r.actions))
    assert all(frames == seen["active_skip"] for frames in seen.values())
    assert all(actions[moment+2:r.cut] == tapes["active_skip"][moment+2:r.cut]
               for actions in tapes.values())
    # The first stage may deliver its completing action also to C. Check whether
    # this satisfies even one of C's clauses at that same instant.
    crossing = {}
    for arm, times in ticks.items():
        boundary = max(times.get("a", 0), times.get("b", 0)) if "a" in times and "b" in times else -1
        crossing[arm] = any(times.get(k) == boundary for k in ("c1", "c2", "done"))
    at_insertion = all(moment < ticks[k].get("b", -1) <= moment+2
                       for k in ("active_skip", "active_keep"))
    anchors = {ts.get("a", -1) for ts in ticks.values()}
    aligned = len(anchors) == 1 and moment+2 < min(anchors) <= r.cut
    strict = (at_insertion and aligned and row["isolated"] == "True" and not any(crossing.values())
              and row["active_b"] == "True" and row["sham_b"] == "False"
              and row["sham_late"] == "False")
    return dict(seed=seed, mission=obs["mission"], verb=row["verb"], op=row["op"],
                moment=moment, gap=int(row["gap"]), cut=r.cut,
                credited=ticks, crossing=crossing, at_insertion=at_insertion, aligned=aligned, strict=strict, actions=tapes)


def main(label):
    with (OUT / (label + "_pairs.csv")).open(encoding="utf8") as f:
        flips = [row for row in csv.DictReader(f) if row["clean"] == row["flip"] == "True"]
    env = setup(SETS[label][0])
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        cases = [check(env, r) for r in flips]
    env.close()
    strict = [x for x in cases if x["strict"]]
    stats = dict(verified=len(cases), strict=len(strict),
                 distinct=len(set(x["seed"] for x in strict)),
                 no_boundary=sum(not any(x["crossing"].values()) for x in cases),
                 max_gap=max((x["gap"] for x in strict), default=None))
    print(label, stats)
    save(label + "_audit", dict(stats=stats, cases=cases))


if __name__ == "__main__":
    main(sys.argv[1])
