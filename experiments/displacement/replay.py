"""Change the dispatch policy and rerun all released tool environments.

Only the dispatch layer is live. Other proposals are fixed logged actions.
"""

from collections import Counter, defaultdict

from experiments.latebind.data import read
from experiments.latebind.firstwrite import aligned

from .discover import Bank, shape, tokens


def dispatch(bank, text, actions, mode, counts):
    """Read only live text, bounded memory and the fixed tool proposals."""
    proposed = bank.step(text)
    p = bank.p
    sig = shape(tokens(text))
    guard = mode in ("gate", "replace", "both") and p.test[3]
    block = guard and any(sig == s for s, _ in p.sources)
    query = sig == p.request
    take = query and proposed and (mode in ("issue", "both") or (
        mode == "replace" and any(x[0] == p.tool for x in actions)))
    sent = False
    for act in actions:
        if act[0] == p.tool:
            if block:
                counts["blocked"] += 1
                continue
            if take:
                if not sent:
                    counts["substituted"] += 1
                    yield proposed
                    sent = True
                continue
        yield act
    if take and not sent:
        counts["added"] += 1
        yield proposed


def replay(teacher, p):
    by_arc = defaultdict(list)
    folder = teacher.root/"runs"/"phasec"/("mini3-"+teacher.domain+"-hard")
    for trace, r in read(folder):
        by_arc[r["seed"], r["condition"], r["arc_id"]].append((r["episode_index"], r, trace))
    result = defaultdict(lambda: defaultdict(Counter))
    for (seed, cond, arc), episodes in by_arc.items():
        label = "heldout" if seed else "seen"
        raw = {}
        for mode in ("raw", "gate", "replace", "issue", "both"):
            counts = Counter()
            b = Bank(p)
            world = teacher.arcs[arc].make_world()
            try:
                for index, r, trace in sorted(episodes):
                    tid = r["task_id"]
                    ref = list(teacher.tasks[tid].user_messages)
                    pre = teacher.grade(world, tid)
                    for _, text, calls in aligned(trace, ref):
                        actions = [(c["name"], c["args"]) for c in calls]
                        for act in dispatch(b, text, actions, mode, counts):
                            teacher.invoke(world, act)
                    after = teacher.grade(world, tid)
                    dep = r["dependent"]
                    earned = after and not pre
                    if mode == "raw":
                        raw[index] = (pre, after, earned)
                        counts["mismatch_pre"] += pre != r["pre_satisfied"]
                        counts["mismatch_score"] += (earned if dep else after) != r["success"]
                    was_pre, was_ok, was_earned = raw[index]
                    if dep:
                        counts.update(n=1, pre=int(pre), final=int(after), earned=int(earned),
                                      helped=int(earned and not was_earned),
                                      harmed=int(was_earned and not earned),
                                      lost_final=int(was_ok and not after),
                                      gained_final=int(after and not was_ok))
                        if was_pre:
                            counts.update(early_now_earned=int(earned),
                                          early_now_unmet=int(not after))
                    else:
                        counts.update(unrelated=1, unrelated_ok=int(after),
                                      lost_other=int(was_ok and not after))
            finally:
                world.conn.close()
            result[label][mode].update(counts)
            if seed and cond == 'C4':
                result['heldout_C4'][mode].update(counts)
    return result
