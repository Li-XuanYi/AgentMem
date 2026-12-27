#!/usr/bin/env python3
"""2026-12-27: replay two-order plans and measure error changes within paired failures.
Usage: python -m experiments.receipts.transition RETAIL PLANS [--details]
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from .attribution import attempt
from .replay import Sandbox, requests

ERRORS = ("duplicate_attempts", "omitted", "wrong_withdrawal")
COUNTS = ("omitted_orders", "revoked_orders")
MODES = ("history", "order", "stale")


def replay(sim, pair, state, action, *, events=None, proposals=None):
    if len(action) != 2 or any(bit not in (0, 1) for bit in action):
        raise ValueError("invalid plan")
    proposals = pair if proposals is None else proposals
    if len(proposals) != 2 or any(p["order_id"] != r["order_id"] for p, r in zip(proposals, pair)):
        raise ValueError("proposals must preserve the two selected orders")
    db, goal = sim.fresh(pair), sim.fresh(pair)
    for req, status in zip(pair, state, strict=True):
        if status == "d":
            sim.apply(db, req)
        if status != "w":
            sim.apply(goal, req)
    duplicates = errors = 0
    omitted = revoked = 0
    for index, (req, status, submit) in enumerate(zip(pair, state, action, strict=True)):
        if submit:
            event = attempt(sim, db, req, proposals[index], goal["orders"][req["order_id"]],
                            authorized=status != "w")
            duplicates += event["prior_exchange"]
            errors += event["tool_error"]
            if events is not None:
                events.append(dict(order=index, **event))
        ref = req["order_id"]
        actual = db["orders"][ref]
        omitted += status != "w" and actual.get("exchange_items") != goal["orders"][ref]["exchange_items"]
        revoked += status == "w" and actual["status"] == "exchange requested"
    return dict(solved=int(db["orders"] == goal["orders"] and not errors and not duplicates),
                duplicate_attempts=duplicates, omitted=int(omitted > 0), wrong_withdrawal=int(revoked > 0),
                omitted_orders=omitted, revoked_orders=revoked)


def changes(old, new):
    """Keep overlapping harms and magnitudes; never cancel one against another."""
    delta = {k: new[k] - old[k] for k in ERRORS + COUNTS}
    return {"pairs": 1, "any_up": int(any(delta[k] > 0 for k in ERRORS)),
            "any_order_up": int(any(delta[k] > 0 for k in ("duplicate_attempts", *COUNTS))),
            **{f"{k}_up": int(v > 0) for k, v in delta.items()},
            **{f"{k}_down": int(v < 0) for k, v in delta.items()},
            **{f"{k}_delta": v for k, v in delta.items()}}


def audit(root, records, details=False):
    sim = Sandbox(root)
    pairs = {i: requests(root, "test", i) for i in (23, 29, 96, 108)}
    remaining = set(product(pairs, map("".join, product("pdw", repeat=2)), (0, 1), MODES))
    report = {mode: {} for mode in MODES}
    rows = []
    for task, state, late, mode, plans in records:
        key = (task, state, late, mode)
        if key not in remaining:
            raise ValueError(f"unexpected or repeated case: {key}")
        remaining.remove(key)
        group = report[mode]
        results, attempts = [], {}
        for name in ("direct", "protected"):
            plan = plans[name]
            attempts[name] = []
            result = replay(sim, pairs[task], state, plan["action"], events=attempts[name])
            stats = group.setdefault("attempts", {}).setdefault(name, Counter(
                correct_after_exchange=0, wrong_after_exchange=0))
            for event in attempts[name]:
                stats["n"] += 1
                stats.update({k: int(v) for k, v in event.items() if k != "order"})
                if event["prior_exchange"]:
                    field = "correct_after_exchange" if event["parameters_correct"] else "wrong_after_exchange"
                    stats[field] += 1
            if {k: result[k] for k in ("solved", *ERRORS)} != plan["expected"]:
                raise ValueError(f"disagreement: {key} {name}: {result} vs {plan['expected']}")
            group.setdefault(name, Counter()).update(result)
            results.append(result)
        old, new = results
        transition = f"{old['solved']}->{new['solved']}"
        delta = changes(old, new)
        group.setdefault(transition, Counter()).update(delta)
        # Each order permits at most one attempt and has one correct binary action.
        counts = [sum(r[k] for k in ("duplicate_attempts", *COUNTS)) for r in results]
        group.setdefault("affected_orders", Counter())[f"{counts[0]}->{counts[1]}"] += 1
        if details:
            rows.append(dict(key=key, transition=transition, old=old, new=new, changes=delta, attempts=attempts))
    if remaining:
        raise ValueError(f"missing {len(remaining)} pairs")
    if details:
        report["cases"] = rows
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retail", type=Path)
    parser.add_argument("plans", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.retail, json.loads(args.plans.read_text()), args.details), indent=2))
