#!/usr/bin/env python3
"""2026-12-27: align independently generated trials before interpreting memory effects.
Usage: python -m experiments.oracle.pairs PATH_TO_HISTORICAL_TRAJECTORIES
"""
import argparse
from collections import defaultdict
from itertools import combinations, zip_longest
import json
from pathlib import Path

FILES = ("gpt-4o-airline", "gpt-4o-retail", "sonnet-35-new-airline", "sonnet-35-new-retail")


def signature(trace):
    def category(content):
        if not content:
            return "empty"
        return "error" if content.lower().startswith("error") else "nonempty"

    return tuple((m["name"], category(m["content"])) for m in trace if m["role"] == "tool")


def contrasts(records):
    """Match v0's first trials only, not the alternate attempts or adjacent messages."""
    groups = defaultdict(list)
    seen = set()
    for r in records:
        key = (r["task_id"], r["trial"])
        if key in seen:
            raise ValueError("duplicate trial")
        seen.add(key)
        if r["trial"] % 2 == 0:
            groups[r["task_id"], signature(r["traj"])].append(r)
    for key in sorted(groups):
        for left, right in combinations(sorted(groups[key], key=lambda r: r["trial"]), 2):
            if left["reward"] != right["reward"]:
                yield left, right


def timeline(trace):
    events = {"user": [], "args": [], "reply": []}
    for i, msg in enumerate(trace):
        if msg["role"] == "user":
            events["user"].append((i, msg["content"]))
        if msg["role"] == "tool":
            events["reply"].append((i, msg["content"]))
        for call in msg.get("tool_calls") or ():
            fn = call["function"]
            args = fn["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            events["args"].append((i, (fn["name"], args)))
    return events


def first_difference(a, b):
    for x, y in zip_longest(a, b):
        if x is None or y is None or x[1] != y[1]:
            return [x[0] if x else None, y[0] if y else None]
    return None


def compare(left, right):
    a, b = timeline(left["traj"]), timeline(right["traj"])
    return dict(task=left["task_id"], trials=[left["trial"], right["trial"]],
                scores=[left["reward"], right["reward"]],
                **{k: first_difference(a[k], b[k]) for k in a})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for name in FILES:
        records = json.loads((args.root / (name+".json")).read_bytes())
        for a, b in contrasts(records):
            print(json.dumps(dict(file=name, **compare(a, b))))


if __name__ == "__main__":
    main()
