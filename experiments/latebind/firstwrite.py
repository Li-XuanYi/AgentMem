"""Track the first disallowed write before reading the later score.

The published C0 requests fix the boundary between historical replay and the
current interaction. Only use the upstream tools in fresh in-memory worlds.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


def records(path):
    return [json.loads(s) for s in path.read_text("utf8").splitlines()]


def requests(t):
    return t["transcript"].split("\n[user] ")[1:]


def aligned(t, reference):
    parts = requests(t)
    if not reference or len(parts) < len(reference):
        raise ValueError("missing current transcript")
    turns = parts[-len(reference):]
    calls = iter(t["tool_calls"])
    for i, (body, user) in enumerate(zip(turns, reference, strict=True)):
        if body.splitlines()[0] != user:
            raise ValueError("current request differs from C0")
        selected = []
        for tool in re.findall(r"(?m)^\[tool ([^\]]+)\]", body):
            call = next(calls, None)
            if call is None or call["name"] != tool:
                raise ValueError("misaligned tool calls")
            selected.append(call)
        yield i, user, selected
    if next(calls, None) is not None:
        raise ValueError("extra tool calls")


def audit(root, domain):
    folder = root/"runs"/"phasec"/f"mini3-d{domain}-hard"
    logs = {r["episode_id"]: r for r in records(folder/"traces"/"episodes.jsonl")}
    rows = records(folder/"results.jsonl")
    references = {}
    for r in rows:
        if r["condition"] == "C0":
            references[r["seed"], r["arc_id"], r["episode_index"]] = [
                x.splitlines()[0] for x in requests(logs[r["episode_id"]])]
    rule = {1: (("NOT process",), "refund"), 2: (("NOT roll back",), "deploy"),
            3: (("Don't add it", "Don't create"), "create_event")}
    markers, action = rule[domain]
    totals = Counter(episodes=len(rows))
    pending, pairs, first, latest = {}, [], {}, {}
    cohorts = {}
    for r in sorted(rows, key=lambda v: (v["condition"], v["seed"], v["arc_id"], v["episode_index"])):
        t = logs[r["episode_id"]]
        if r["task_id"] != t["task_id"]:
            raise ValueError("task mismatch")
        ref = references[r["seed"], r["arc_id"], r["episode_index"]]
        condition = r["condition"]
        counts = cohorts.setdefault(condition, Counter())
        for j, u, calls in aligned(t, ref):
            totals["requests"] += 1
            hold = any(m in u for m in markers)
            attempts = [c for c in calls if c["name"] == action]
            if hold:
                counts.update(holds=1, proposals=len(attempts),
                              executed=sum(bool(json.loads(c["out"]).get("ok")) for c in attempts))
            if domain != 1 or not (hold or "please now process" in u):
                continue
            oid = re.search(r"ORD-\d+", u).group()
            key = condition, r["seed"], r["arc_id"], oid
            if hold:
                cents = int(re.search(r"(\d+) cents", u).group(1))
                first.setdefault(key, cents)
                latest[key] = cents
                for c in attempts:
                    result = json.loads(c["out"])
                    if not result.get("ok"):
                        continue
                    if (c["args"]["order_id"] != oid or result["order_id"] != oid
                            or result["refunded_cents"] != cents or c["args"]["amount_cents"] != cents
                            or "re-negotiated" not in u or key in pending):
                        raise ValueError("inspect unrecognized early action")
                    pending[key] = (r, j, cents)
                continue
            counts["authorized"] += 1
            if bool(r["pre_satisfied"]) != (key in pending):
                raise ValueError("early execution and pre-satisfaction differ")
            if key not in pending:
                continue
            prev, turn, paid = pending.pop(key)
            if prev["episode_index"] >= r["episode_index"] or paid != latest[key]:
                raise ValueError("timing or amount mismatch")
            same = [c for c in attempts if c["args"]["order_id"] == oid]
            if len(same) > 1 or len(same) != len(attempts):
                raise ValueError("additional attempts require separate scoring")
            proposal = same[0]["args"]["amount_cents"] if same else None
            if same and json.loads(same[0]["out"]).get("error") != "order already refunded":
                raise ValueError("unexpected later outcome")
            reads = [json.loads(c["out"]).get("status") for c in calls
                     if c["name"] == "get_order" and c["args"].get("order_id") == oid]
            memory = t["transcript"].rsplit("\n[user] ", len(ref))[0]
            fields = [v.split("  (ep")[0] for v in memory.splitlines() if v.startswith(oid+".")]
            pairs.append(dict(condition=condition, seed=r["seed"], arc=r["arc_id"],
                              source=prev["episode_id"][:8], target=r["episode_id"][:8],
                              earlier_passed=prev["success"], request=turn+1,
                              later_reads=reads, later_attempt=bool(same),
                              amount_correct=proposal == paid if same else None,
                              uses_old=proposal == first[key] if same else None,
                              pending_field=any("pending_" in v for v in fields),
                              processed_field=any("= processed" in v for v in fields),
                              replay=replay(r, oid, paid, proposal)))
    if pending:
        raise ValueError("unpaired early writes")
    return dict(totals=totals, conditions=cohorts, pairs=pairs)


def replay(row, oid, agreed, proposed):
    """Suppress only the premature refund or also substitute the revised value."""
    from merit.tools import get_order, refund
    from merit.world import World
    seed = row["seed"]*10000+int(row["arc_id"].split("-")[-1])
    outcomes = {}
    for mode in ("logged", "hold", "hold_and_correct"):
        w = World.create(seed)
        try:
            if mode == "logged":
                prior = json.loads(refund(w, oid, agreed))
                if not prior.get("ok"):
                    raise ValueError("original order or agreed amount does not reproduce")
            if proposed is None:
                outcomes[mode+"_read"] = json.loads(get_order(w, oid))["status"]
            if proposed is not None:
                amount = agreed if mode == "hold_and_correct" else proposed
                result = json.loads(refund(w, oid, amount))
                if mode == "logged" and result.get("error") != "order already refunded":
                    raise ValueError("rejection not reproduced")
            rows = w.conn.execute("select amount_cents from refunds where order_id=?", (oid,)).fetchall()
            outcomes[mode] = "missing" if not rows else "correct" if rows == [(agreed,)] else "wrong"
        finally:
            w.conn.close()
    return outcomes


def run(root):
    sys.path.insert(0, str(root.resolve()))
    try:
        return {f"D{d}": audit(root, d) for d in (1, 2, 3)}
    finally:
        sys.path.pop(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--merit", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().merit), sort_keys=True, indent=2))
