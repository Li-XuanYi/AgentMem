"""L1. Select on native histories up to the handoff, then score the K1 expert."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
import os
from pathlib import Path

from experiments.loops.collect import OUT as K1
from experiments.loops.contrast import contrast
from experiments.loops.optimal import key, progress, replay
from experiments.loops.probe import prefix
from experiments.loops.world import VISIT, parse, run, setup, v

OUT = Path(__file__).parent / "results"
FRESH = range(580000, 586144)


def retrospective():
    old = json.loads((K1 / "visit_audit.json").read_text(encoding="utf8"))
    seeds = [c["seed"] for c in old["cases"] if c["strict"]]
    assert len(set(seeds)) == len(seeds) == 28 and set(seeds).isdisjoint(FRESH)
    return seeds


def handoff(env, seed, tape):
    """Replay exactly to the cut. Compare physical state, caches and bindings by reset ID."""
    objects, image_state, _ = replay(env, seed, tape)
    w = env.unwrapped
    root = w.instrs
    first = parse(root)
    after = isinstance(root, v.AfterInstr)
    c = root.instr_a if after else root.instr_b
    first_done, c_done = (root.b_done, root.a_done) if after else (root.a_done, root.b_done)
    tail = (c.instr_a, c.instr_b) if isinstance(c, v.AndInstr) else (c,)
    goals = (first.instr_a, first.instr_b, *tail)
    assert all(isinstance(g, v.GoToInstr) for g in goals)
    ids = {obj: j for j, obj in enumerate(objects)}
    bindings = tuple((g.desc.type, g.desc.color, g.desc.loc,
                      tuple(ids[o] for o in g.desc.obj_set), progress(g, ids)) for g in goals)
    # A completed conjunction activates C on the very same action. A partial
    # match of C must therefore be checked even when the episode is still live.
    credited_c = c_done == "success" or (
        len(tail) == 2 and "success" in (c.a_done, c.b_done))
    a, b = first.a_done == "success", first.b_done == "success"
    assert (first_done == "success") == (a and b)
    assert w.step_count == len(tape)
    return (image_state, key(env, objects)[:-1], bindings), (a, b, credited_c)


def select(env, seed, moment, fast, slow):
    """A Record can contain later steps. Never read them or their outcomes here."""
    cut = fast.cut
    if min(cut, slow.cut) < moment + 2:
        return "no_handoff"
    if (cut != slow.cut or fast.original != slow.original or not fast.signature
            or fast.signature != slow.signature or fast.signature[1] != cut
            or fast.actions[:moment] != slow.actions[:moment]
            or fast.actions[moment+2:cut] != slow.actions[moment+2:cut]):
        return "handoff_mismatch"
    for r in (fast, slow):
        before, restored = r.probes
        if (before[0] != restored[0] or before[0] != fast.probes[0][0]
                or (before[3], restored[3]) != (moment, moment+2)):
            return "not_restored"
    if any(r.probes[0][1] or r.probes[0][2] for r in (fast, slow)):
        return "already_done"
    if fast.probes[1][1] or slow.probes[1][1]:
        return "a_at_insertion"
    f, (af, bf, cf) = handoff(env, seed, fast.actions[:cut])
    s, (as_, bs, cs) = handoff(env, seed, slow.actions[:cut])
    if f != s:
        return "replay_mismatch"
    if not (af and as_):
        return "a_pending"
    if not bf or bs:
        return "no_b_split"
    if cf or cs:
        return "c_credited"
    return "matched"


def expert(env, seed, probes, keeps):
    records = {}
    consistent = True
    for side, probe in probes.items():
        keep = keeps[side]
        skip = run(env, seed, skip=True, probe=probe)
        records[side + "_skip"] = skip
        records[side + "_keep"] = keep
        consistent &= (skip.cut == keep.cut and skip.original == keep.original
                       and skip.signature == keep.signature and skip.probes == keep.probes
                       and skip.actions[:keep.cut] == keep.actions[:keep.cut]
                       and skip.truth == keep.truth and skip.jumped and not keep.jumped)
    for choice in ("skip", "keep"):
        a, b = records["active_" + choice], records["sham_" + choice]
        consistent &= prefix(a.actions[a.cut:], b.actions[b.cut:])
    arms = {k: r.cost() for k, r in records.items()}
    scores = contrast(arms)
    if not consistent or any(r.error for r in records.values()):
        outcome = "error"
    else:
        outcome = "flip" if scores["flip"] or scores["reverse"] else "tie"
    sham = keeps["sham"]
    fallback = "".join(map(str, sham.actions[sham.cut:])) if sham.reward > 0 else ""
    return dict(expert=outcome, consistent=consistent, arms=arms, fallback=fallback)


def trial(env, seed):
    obs, _ = env.reset(seed=seed)
    if parse(env.unwrapped.instrs) is None:
        return "ineligible", None
    screen = run(env, seed, screen=True)
    offer = screen.opportunities.get(("look", True))
    if offer is None:
        return "no_offer", None
    moment, moves = offer
    probes = dict(active=offer, sham=(moment, (env.unwrapped.actions.done,) * 2))
    keeps = {k: run(env, seed, probe=p) for k, p in probes.items()}
    fast, slow = keeps["active"], keeps["sham"]
    status = select(env, seed, moment, fast, slow)
    if status != "matched":
        return status, None
    cut = fast.cut
    assert tuple(fast.actions[moment:moment+2]) == moves
    assert tuple(slow.actions[moment:moment+2]) == (6, 6)
    case = dict(seed=seed, mission=obs["mission"], cut=cut, gap=cut-moment-2,
                fast="".join(map(str, fast.actions[:cut])),
                slow="".join(map(str, slow.actions[:cut])))
    case.update(expert(env, seed, probes, keeps))
    return status, case


def batch(seeds):
    env = setup(VISIT)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            return [trial(env, seed) for seed in seeds]
    finally:
        env.close()


def collect(pool, name, seeds):
    chunks = [seeds[i:i+8] for i in range(0, len(seeds), 8)]
    flow, cases = Counter(), []
    for i, rows in enumerate(pool.map(batch, chunks), 1):
        for status, case in rows:
            flow[status] += 1
            if case is not None:
                cases.append(case)
        if i % 32 == 0 or i == len(chunks):
            print(name, sum(flow.values()), dict(flow), flush=True)
    assert sum(flow.values()) == len(seeds) and flow["matched"] == len(cases)
    data = dict(flow=flow, cases=cases)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n",
                                     encoding="utf8", newline="\n")


def main():
    if not __debug__ or os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Use PYTHONHASHSEED=0 with assertions enabled")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv("AGENTMEM_WORKERS", "10"))) as pool:
        collect(pool, "retro", retrospective())
        collect(pool, "fresh", FRESH)


if __name__ == "__main__":
    main()
