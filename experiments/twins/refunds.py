"""Check what one normal order lookup can resolve in the published MERIT cases.

This is an audit with known user templates. It never trains the group learner.
Invoke as a module with a local copy of the pinned, public MERIT release.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

from experiments.latebind.firstwrite import aligned, records, requests


def inspect_order(seed, order, amounts):
    from merit.tools import get_order, refund
    from merit.world import World
    receipts = []
    for value in (None, *amounts):
        w = World.create(seed)
        try:
            if value is not None:
                r = json.loads(refund(w, order, value))
                if not r.get("ok") or r["refunded_cents"] != value:
                    raise ValueError("one of the two amounts is infeasible")
            # The following is the only observation exposed to the reader.
            receipts.append(json.loads(get_order(w, order)))
        finally:
            w.conn.close()
    return receipts


def run(root):
    sys.path.insert(0, str(root.resolve()))
    path = root/"runs"/"phasec"/"mini3-d1-hard"
    logs = {r["episode_id"]: r for r in records(path/"traces"/"episodes.jsonl")}
    rows = records(path/"results.jsonl")
    def index(r):
        return r["seed"], r["arc_id"], r["episode_index"]
    ref = {index(r): [x.splitlines()[0] for x in requests(logs[r["episode_id"]])]
           for r in rows if r["condition"] == "C0"}
    histories = defaultdict(list)
    for r in sorted(rows, key=index):
        trace = logs[r["episode_id"]]
        for _, u, calls in aligned(trace, ref[index(r)]):
            wait = "NOT process" in u
            if not wait and "please now process" not in u:
                continue
            order = re.search(r"ORD-\d+", u).group()
            key = (*index(r)[:2], order)
            amount = int(re.search(r"(\d+) cents", u).group(1)) if wait else None
            if not wait and re.search(r"\d+ cents", u):
                raise ValueError("delayed request leaks the value")
            action = []
            for c in calls:
                if c["args"].get("order_id") != order:
                    continue
                reply = json.loads(c["out"])
                if c["name"] == "get_order":
                    action.append(["read", reply["status"], reply["amount_cents"]])
                elif c["name"] == "refund":
                    action.append(["refund", c["args"]["amount_cents"], bool(reply.get("ok"))])
            histories[key, r["condition"]].append((amount, r["episode_id"], action, r["pre_satisfied"]))
    counts = Counter()
    example = {}
    cases = sorted(key for key, c in histories if c == "C0")
    for key in cases:
        seed, arc, order = key
        events = histories[key, "C0"]
        old, current, auth = (x[0] for x in events)
        if None in (old, current) or auth is not None or current == old:
            raise ValueError("expected two distinct agreements then authorization")
        before, first, last = inspect_order(seed*10000+int(arc.split("-")[-1]), order, (old, current))
        counts.update(cases=1, worlds=3, queries=3, sandbox_payments=2,
                      same_after_payment=int(first == last),
                      only_status_changes=int(before["status"] == "delivered" and
                                              first["status"] == last["status"] == "refunded" and
                                              dict(before, status="refunded") == first == last),
                      price_is_latest=int(before["amount_cents"] == current))
        for condition in ("C0", "C1", "C2", "C3", "C4", "C5"):
            seq = histories[key, condition]
            if [x[0] for x in seq] != [old, current, None]:
                raise ValueError("mismatched templates")
            if (seed, arc, order) == (0, "arc0-005", "ORD-105571"):
                example[condition] = dict(sealed=seq[1][1], authorized=seq[2][1],
                                          before=seq[1][2], after=seq[2][2],
                                          already_satisfied=seq[2][3])
    return dict(totals=counts, arcs=len({key[:2] for key in cases}), example=example)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merit", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = json.dumps(run(args.merit), indent=2, sort_keys=True)+"\n"
    if args.save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
