#!/usr/bin/env python3
"""2026-12-27: distinguish argument errors from rejected, already completed exchanges.
Usage: python -m experiments.receipts.attribution RETAIL [--details]
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .replay import Sandbox, requests


def attempt(sim, db, expected, proposed, goal, *, authorized=True):
    """One selected order. Snapshot the intended goal, observe the actual write."""
    before = db["orders"][expected["order_id"]]
    prior = before["status"] == "exchange requested"
    met = before == goal
    oid = proposed["order_id"]
    previous = deepcopy(db["orders"].get(oid))
    reply = sim.exchange(db, **proposed)
    return dict(parameters_correct=proposed == expected,
                executed=db["orders"].get(oid) != previous,
                target_met_before=met, prior_exchange=prior,
                authorized=authorized, tool_error=reply.startswith("Error"))


def controls(root, details=False):
    """Change only the replacement SKU, preserving item, order and payment method."""
    sim = Sandbox(root)
    rows = []
    for task in (23, 29, 96, 108):
        pair = requests(root, "test", task)
        for index, req in enumerate(pair):
            oid = req["order_id"]
            original, = req["item_ids"]
            replacement, = req["new_item_ids"]
            order = sim.source["orders"][oid]
            pid = next(i["product_id"] for i in order["items"] if i["item_id"] == original)
            variants = sim.source["products"][pid]["variants"]
            alternate = min(k for k, v in variants.items()
                            if v["available"] and k not in (original, replacement))
            wrong = dict(req, new_item_ids=[alternate])
            goal = sim.apply(sim.fresh(pair), req)
            for condition, prior, proposal in (
                ("pending_correct", None, req),
                ("pending_wrong", None, wrong),
                ("done_correct", req, req),
                ("done_wrong", req, wrong),
                ("other_done_correct", wrong, req),
                ("out_of_stock", None, req),
            ):
                db = sim.fresh(pair)
                if prior:
                    sim.apply(db, prior)
                if condition == "out_of_stock":
                    db["products"] = deepcopy(db["products"])
                    db["products"][pid]["variants"][replacement]["available"] = False
                event = attempt(sim, db, req, proposal, goal)
                rows.append(dict(task=task, order=index, condition=condition,
                                 same_sku=original == replacement, **event))
    if details:
        return rows
    summary = {}
    for row in rows:
        bucket = summary.setdefault(row["condition"], dict(n=0))
        bucket["n"] += 1
        for k, v in row.items():
            if isinstance(v, bool):
                bucket[k] = bucket.get(k, 0) + int(v)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retail", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    print(json.dumps(controls(args.retail, args.details), indent=2))
