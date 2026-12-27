"""Post hoc finite study. Protect the reference policy's successful decisions."""

from collections import Counter, defaultdict
from itertools import product
import json
import os
from pathlib import Path

from experiments.receipts.adapter import classify
from experiments.receipts.replay import Sandbox, requests
from experiments.switches.retail_env import FIXTURES
from .finite import fit
from .retail import ACTIONS, STATES, assess, bank, moves


def search(rewards, evidence, reference, *, protect=True, fixed=None, risks=None):
    """Optimize the common decoder without giving it the channel or hidden labels."""
    _, old, reference_dec, _ = reference
    targets = []
    for s, j, reply in evidence:
        z = old[s]
        p = reference_dec.get((z, j, reply), reference_dec[z])
        allowed = set(range(4))
        if protect and rewards[s][p]:
            allowed = {q for q in allowed if rewards[s][q]}
        if risks is not None:
            allowed = {q for q in allowed if all(risks[s][q][field] <= risks[s][p][field]
                       for field in ("duplicate_attempts", "wrong_withdrawal", "omitted"))}
        targets.append((s, j, reply, allowed))
    if fixed is None:
        candidates = (dict(zip(STATES, (0,)+bits))
                      for bits in product((0, 1), repeat=len(STATES)-1))
    else:
        candidates = [fixed]
    best, feasible = None, 0
    for code in candidates:
        bins = defaultdict(list)
        for s, j, reply, allowed in targets:
            bins[code[s], j, reply].append((s, allowed))
        decoder, value = {}, 0
        for key, group in bins.items():
            scores = [(sum(rewards[s][p] for s, _ in group), -p) for p in range(4)
                      if all(p in allowed for _, allowed in group)]
            if not scores:
                break
            wins, plan = max(scores)
            decoder[key] = -plan
            value += wins
        else:
            feasible += 1
            if best is None or value > best[0]:
                best = value, code, decoder
    if best is None:
        raise RuntimeError("no common safe decoder")
    value, code, decoder = best
    _, _, fallback, trans = fit(rewards, moves(), fixed=code)
    return (value, code, {**fallback, **decoder}, trans), feasible


def run():
    root = Path(os.environ["AGENTMEM_TAU_RETAIL"])
    sim = Sandbox(root)
    pair = requests(root, *FIXTURES[0])
    train, current = bank(sim, pair)
    rewards = {s: [int(x["clean"] and not x["duplicate_attempts"]) for x in plans]
               for s, plans in train.items()}
    plans = {s: ACTIONS[a.index(1)] for s, a in rewards.items()}
    direct = fit(rewards, moves(), fixed={s: p[0] for s, p in plans.items()})
    relation = {s: int(p[0] != p[1]) for s, p in plans.items()}
    evidence = []
    for s, j in product(STATES, (0, 1)):
        symbol = classify(pair[j], json.loads(current[s][j]))
        evidence.extend([(s, j, s[j]), (s, j, {"accepted": "d", "open": "p"}[symbol])])
    variants, audit = {"direct": direct}, {}
    for key, guard, fixed in (("no_more_harm", True, None), ("protected", True, None), ("unrestricted", False, None),
                              ("direct_refit", True, direct[1]), ("fixed_xor", True, relation)):
        policy, count = search(rewards, evidence, direct, protect=guard, fixed=fixed,
                               risks=train if key == 'no_more_harm' else None)
        variants[key] = policy
        audit[key] = dict(feasible=count, score=policy[0], same_as_xor=policy[1] == relation)
    report = {}
    for split, task in FIXTURES[1:]:
        pair = requests(root, split, task)
        scores, current = bank(sim, pair)
        for mode in ("history", "order", "stale"):
            totals = report.setdefault(mode, {})
            for s, j in product(STATES, (0, 1)):
                old = assess(pair, scores, current, direct, s, None, j, mode)
                for key, policy in variants.items():
                    row = assess(pair, scores, current, policy, s, None, j, mode)
                    t = totals.setdefault(key, Counter())
                    t["n"] += 1
                    t["peak_bytes"] = max(t["peak_bytes"], row.pop("payload"))
                    t["regressed"] += int(old["solved"] and not row["solved"])
                    t["rescued"] += int(not old["solved"] and row["solved"])
                    t.update(row)
    return {"training": audit, "evaluation": report}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
