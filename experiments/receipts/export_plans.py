#!/usr/bin/env python3
"""2026-12-27: capture selected plans before scoring in the pinned research tree.
Usage from that tree: python - < /path/to/export_plans.py > /tmp/plans.json
"""
import argparse
import json
import subprocess
from pathlib import Path
from unittest.mock import patch


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if rev != "0347e6a30b75eab0aab2727f6128337281ae3f3b":
        raise ValueError("Use the pinned research checkout")
    from experiments.relational import protect as p

    policies, tasks, records = {}, {}, {}
    search, requests, assess = p.search, p.requests, p.assess

    def train(rewards, evidence, reference, *, protect=True, fixed=None, risks=None):
        result = search(rewards, evidence, reference, protect=protect, fixed=fixed, risks=risks)
        if protect and fixed is None and risks is None:
            policies[id(reference)] = "direct"
            policies[id(result[0])] = "protected"
        return result

    def load(root, split, task):
        pair = requests(root, split, task)
        tasks[id(pair)] = task
        return pair

    def trace(pair, scores, current, program, state, update, late, mode):
        name = policies.get(id(program))
        if not name:
            return assess(pair, scores, current, program, state, update, late, mode)

        selected = []

        class Plans:
            def __getitem__(self, index):
                selected.append(p.ACTIONS[index])
                return scores[state][index]

        result = assess(pair, {state: Plans()}, current, program, state, update, late, mode)
        action, = selected
        key = (tasks[id(pair)], "".join(state), late, mode)
        row = records.setdefault(key, {})
        value = dict(action=action, expected={k: result[k] for k in (
            "solved", "duplicate_attempts", "omitted", "wrong_withdrawal")})
        if row.setdefault(name, value) != value:
            raise ValueError("inconsistent repeated decision")
        return result

    with patch.multiple(p, search=train, requests=load, assess=trace):
        if p.run() != json.loads(Path("experiments/relational/protect.json").read_text()):
            raise ValueError("source results differ")
    print(json.dumps([[*key, row] for key, row in records.items()]))


if __name__ == "__main__":
    main()
