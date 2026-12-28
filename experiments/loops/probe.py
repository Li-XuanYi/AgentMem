"""Equal-duration local actions. All four branches are rolled to the native endpoint."""
from .contrast import contrast
from .world import run


def prefix(x, y):
    return x[:min(len(x), len(y))] == y[:min(len(x), len(y))]


def quartet(env, seed, verb, op, same, moment, moves):
    runs = {}
    for history, seq in (("active", moves), ("sham", (env.unwrapped.actions.done,) * 2)):
        for decision in ("skip", "keep"):
            runs[history + "_" + decision] = run(
                env, seed, skip=decision == "skip", probe=(moment, seq))
    a, b, s, t = runs.values()
    cut = a.cut
    assert all(r.original == a.original for r in runs.values())
    equal = all(
        r.signature and r.signature == a.signature and r.cut == cut
        and len(r.probes) == 2 and r.probes[0][0] == r.probes[1][0] == a.probes[0][0]
        and r.actions[:moment] == a.actions[:moment]
        and r.actions[moment+2:cut] == a.actions[moment+2:cut] for r in runs.values())
    matched = prefix(a.actions[moment+2:], s.actions[moment+2:]) and prefix(
        b.actions[moment+2:], t.actions[moment+2:])
    if equal:
        assert a.mask == b.mask and s.mask == t.mask
        assert a.truth == b.truth and s.truth == t.truth
    clean = bool(equal and matched and not any(r.error for r in runs.values()))
    # Evaluator only. This restriction never conditions learning or deployment.
    isolated = clean and not any(r.probes[0][1] or r.probes[1][1]
                                 or r.probes[0][2] for r in runs.values())
    row = dict(seed=seed, verb=verb, op=op, same=same, moment=moment,
               gap=cut - moment - 2 if equal else -1, clean=clean, matched=matched,
               equal=equal, isolated=isolated, active_b=a.truth, sham_b=s.truth,
               active_late=a.late, sham_late=s.late,
               **{k: r.cost() for k, r in runs.items()})
    row.update(contrast(row))
    if not (clean and same and row["flip"]):
        return row, None
    evidence = dict(row=row, mission=env.unwrapped.mission, cut=cut,
                    actions={k: "".join(str(x) for x in r.actions)
                             for k, r in runs.items()})
    return row, evidence
