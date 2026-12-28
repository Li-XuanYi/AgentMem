"""Evaluate on unmodified trajectories. A controller can decide only at the B handoff."""
import json
from functools import cache
from pathlib import Path
from statistics import fmean

from experiments.handover.scores import paired
from .world import HAND, VERBS, run


@cache
def models():
    path = Path(__file__).parent / "results" / "train_model.json"
    return json.loads(path.read_text(encoding="utf8"))["models"]


def natural(env, seed, expert, first):
    rules = models()
    verb = VERBS[type(first.instr_b)] if first else ""
    hand = HAND.get(verb, 0)
    triggers = [i for i, z in enumerate(expert.events, 1) if z & hand]
    called = expert.cut >= 0
    decisions = {method: bool(called and m[verb] & expert.mask) for method, m in rules.items()}
    decisions["recent32"] = called and any(hand & z for z in expert.events[-32:])
    decisions["current"] = called and bool(expert.events and expert.events[-1] & hand)
    decisions["expert"] = False
    # Run K1 with an online bit for every eligible task; test equality to branch reuse.
    replayed = bool(first and (called or seed % 17 == 0))
    k1 = run(env, seed, rule=rules["paired"][verb]) if replayed else expert
    assert k1.cut == expert.cut and k1.jumped == decisions["paired"]
    assert k1.actions[:k1.cut] == expert.actions[:expert.cut]
    if not k1.jumped:
        assert k1.actions == expert.actions and k1.reward == expert.reward
    alt = k1 if k1.jumped else run(env, seed, skip=True) if any(decisions.values()) else expert
    assert alt.cut == expert.cut and alt.actions[:alt.cut] == expert.actions[:expert.cut]
    result = dict(seed=seed, verb=verb, called=int(called), cut=expert.cut,
                  truth=int(expert.truth), mask=expert.mask, triggers=len(triggers),
                  first_gap=expert.cut-triggers[0] if called and triggers else -1,
                  last_gap=expert.cut-triggers[-1] if called and triggers else -1,
                  online=int(replayed), audit=int(seed % 97 == 0 or k1.jumped))
    if result["audit"]:
        # Direct execution without the interception on a reproducible subset.
        stock = run(env, seed, stock=True)
        assert stock.actions == expert.actions and stock.reward == expert.reward
        if k1.jumped:
            check = run(env, seed, skip=True)
            assert check.actions == k1.actions and check.reward == k1.reward
    for method, decision in sorted(decisions.items()):
        branch = alt if decision else expert
        result[method + "_skip"] = int(decision)
        for key, val in branch.cost().items():
            if key != "mask":
                result[method + "_" + key] = val
    result["alt_late"] = int(alt.late)
    return result


def report(rows):
    data = {}
    for name in [*models(), "recent32", "current", "expert"]:
        key = name + "_"
        diffs = [r[key+"reward"] - r["expert_reward"] for r in rows]
        data[name] = dict(
            success=sum(r[key+"success"] for r in rows),
            timeout=sum(r[key+"timeout"] for r in rows),
            errors=sum(bool(r[key+"error"]) for r in rows),
            steps=sum(r[key+"steps"] for r in rows),
            reward=fmean(r[key+"reward"] for r in rows),
            skips=sum(r[key+"skip"] for r in rows),
            false_skip=sum(r[key+"skip"] and not r["truth"] for r in rows),
            miss=sum(r["truth"] and not r[key+"skip"] for r in rows),
            repairs=sum(r[key+"success"] > r["expert_success"] for r in rows),
            harms=sum(r[key+"success"] < r["expert_success"] for r in rows),
            wins=sum(x > 0 for x in diffs), losses=sum(x < 0 for x in diffs))
    main = paired([r["paired_reward"] - r["expert_reward"] for r in rows])
    main["passed"] = int(main["won"] and data["paired"]["harms"] == 0)
    return dict(methods=data, paired_vs_expert=main, n=len(rows),
                eligible=sum(bool(r["verb"]) for r in rows),
                reached=sum(r["called"] for r in rows), audits=sum(r["audit"] for r in rows),
                online=sum(r["online"] for r in rows),
                by_verb={v: dict(n=sum(r["verb"] == v for r in rows),
                                 skips=sum(r["verb"] == v and r["paired_skip"] for r in rows),
                                 saved=sum(r["expert_steps"] - r["paired_steps"]
                                           for r in rows if r["verb"] == v)) for v in HAND})
