"""Prespecified native pair comparisons. The audit modes share length limits."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from ..commitment.flex_run import rollout as extra
from ..commitment.native import environment, inference, paired
from .audit import ROOT
from .policy import MODES, act

START = 743000
COUNT = 2048
CONTROLS = ("extra", "ordinal", "old")
METHODS = ("front", *CONTROLS, "reverse")
LABELS = ("replay", "trim", "edge", "full", "pay_old", "visible_old")


def play(env, seed, mode, *, tight=False, match=False, reuse=False, shared=False):
    obs, _ = env.reset(seed=seed)
    reward = state = None
    score = 0
    events = Counter()
    done = set()
    path = []
    promises = 0
    for step in range(104):
        board = tuple(obs.tolist())
        a, state, event = act(mode, state, board, reward, tight=tight, match=match,
                              reuse=reuse, shared=shared)
        assert len(state) == 3 and a not in done
        if step % 2:
            assert a != path[-1]
        path.append(a)
        events[event] += 1
        obs, reward, terminal, timeout, _ = env.step(a)
        assert (reward == 0) == (step % 2 == 0)
        if event in ("known", "cash") or promises:
            assert reward > 0
        promises = int(event in LABELS)
        if reward > 0:
            done.update(path[-2:])
        score += reward
        if terminal or timeout:
            break
    ticks = round(score*52)
    miss = (len(path)-len(done))//2
    assert (terminal or timeout) and terminal == (len(done) == 52)
    assert ticks == len(done)-miss and abs(score*52-ticks) < 1e-8
    return (dict(ticks=ticks, complete=int(terminal), flips=len(path), misses=miss,
                 revisits=len(path)-len(set(path)), timeout=int(timeout)),
            path, events)


def unordered(path):
    return [sorted(pair) for pair in zip(path[::2], path[1::2], strict=True)]


def batch(seeds):
    env, _ = environment()
    events = {m:Counter() for m in MODES}
    used = {m:Counter() for m in MODES}
    out = []
    for seed in seeds:
        r, _ = extra(env, seed, "extra", 3)
        rows = {"extra":{k:r[k] for k in ("ticks", "complete", "flips", "misses", "revisits", "timeout")}}
        paths = {}
        for m in MODES:
            rows[m], paths[m], counts = play(env, seed, m)
            events[m].update(counts)
            used[m].update(counts.keys())
        assert unordered(paths["same_new"]) == unordered(paths["same_old"])
        assert rows["same_new"] == rows["same_old"]
        out.append(rows)
    env.close()
    return out, events, used


def holm(ps):
    adjusted = {}
    high = 0.
    for i, m in enumerate(sorted(ps, key=ps.get)):
        high = max(high, min(1., ps[m]*(len(ps)-i)))
        adjusted[m] = high
    return adjusted


def study():
    env, origin = environment()
    env.close()
    report = dict(origin=origin, start=START, deals=COUNT, bits=24,
                  matched_pair_checks=COUNT, episodes=0, actions=0, methods={}, comparisons={})
    events = {m:Counter() for m in MODES}
    used = {m:Counter() for m in MODES}
    samples = {m:[] for m in (*MODES, "extra")}
    batches = [range(i, i+64) for i in range(START, START+COUNT, 64)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for j, (deals, hist, active) in enumerate(pool.map(batch, batches), 1):
            for rows in deals:
                for m, row in rows.items():
                    samples[m].append(row)
                    report["episodes"] += 1
                    report["actions"] += row["flips"]
            for m in MODES:
                events[m].update(hist[m])
                used[m].update(active[m])
            if not j % 4:
                print("deals", len(samples["front"]), flush=True)

    assert all(len(v) == COUNT for v in samples.values())
    for m, rows in samples.items():
        s = {k:sum(r[k] for r in rows)/COUNT for k in rows[0]}
        s["return"] = s.pop("ticks")/52
        s["successes"] = sum(r["complete"] for r in rows)
        if m != "extra":
            s.update(events=dict(events[m]), deals_with_event=dict(used[m]))
        report["methods"][m] = s

    a = samples["front"]
    for m in METHODS[1:]:
        b = samples[m]
        comp = paired(52, a, b)
        comp["completion"] = inference([r["complete"]-s["complete"] for r,s in zip(a,b)], 1)
        report["comparisons"][m] = comp
    tests = {m:report["comparisons"][m]["completion"]["p"] for m in CONTROLS}
    report["holm"] = holm(tests)
    # Store the primary outcomes per deal for independent paired reanalysis.
    lines = ["seed,"+",".join(m+"_"+k for m in METHODS for k in ("complete", "ticks", "flips"))]
    for j in range(COUNT):
        lines.append(",".join([str(START+j)]+[str(samples[m][j][k]) for m in METHODS
                                              for k in ("complete", "ticks", "flips")]))
    ROOT.mkdir(exist_ok=True)
    (ROOT / "pairs.csv").write_bytes(("\n".join(lines)+"\n").encode("ascii"))
    (ROOT / "native.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    result = study()
    for name, stats in result["methods"].items():
        print(name, stats["successes"], stats["return"])
    print(result["holm"])
