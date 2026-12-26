#!/usr/bin/env python3
"""2026-12-26: audit both sides of receipt decisions on held-out orders.
Usage: python -m experiments.receipts.paired PATH_TO_RETAIL [--details]
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from .replay import METHODS, SCENARIOS, Sandbox, calibrate, evaluate, requests

# Shared control cases count once towards single-case totals.
PAIRS = {
    "delivery": ("lost_open", "lost_accepted"),
    "withdrawal": ("approved", "withdrawn"),
    "receipt_loss": ("confirmed", "lost_accepted"),
}


def summarize(rows):
    totals = Counter(reads=0, query_bytes=0, reply_bytes=0)
    for row in rows:
        for case in SCENARIOS:
            for key, value in row[case].items():
                if key == "peak_payload":
                    totals[key] = max(totals[key], value)
                else:
                    totals[key] += value
        for name, (left, right) in PAIRS.items():
            totals[name] += int(row[left]["resolved"] and row[right]["resolved"])
    return dict(totals)


def audit(folder, details=False):
    sim = Sandbox(folder)
    train = requests(folder, "train", 83)
    programs = calibrate(sim, train)
    users = {sim.source["orders"][train[0]["order_id"]]["user_id"]}
    fixtures = {}
    for task in (23, 29, 96, 108):
        a, b = requests(folder, "test", task)
        user, = {sim.source["orders"][r["order_id"]]["user_id"] for r in (a, b)}
        if user in users or a["order_id"] == b["order_id"] or any(
            len(r["item_ids"]) != 1 for r in (a, b)
        ):
            raise ValueError(f"invalid independent pair: {task}")
        users.add(user)
        fixtures[task] = [a, b]

    results = {}
    for channel in ("current", "missing", "silent_stale"):
        results[channel] = {}
        for method in METHODS:
            program = programs.get(method)
            size = len(program.payload()) if program else 0
            rows = {}
            for task, pair in fixtures.items():
                rows[task] = {
                    case: evaluate(sim, pair, program, method, channel, 512 - size, cases=(case,))
                    for case in SCENARIOS
                }
            record = dict(program_bytes=size, **summarize(rows.values()))
            if details:
                record["tasks"] = rows
            results[channel][method] = record
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retail", type=Path)
    parser.add_argument("--details", action="store_true", help="include each task and scenario")
    args = parser.parse_args()
    print(json.dumps(audit(args.retail, args.details), indent=2))
