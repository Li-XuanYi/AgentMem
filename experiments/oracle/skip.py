#!/usr/bin/env python3
"""2026-12-27: distinguish a corrected argument from suppressing a write.
Usage: python -m experiments.oracle.skip /path/to/tau-bench > /tmp/skip.json
"""
import argparse
import ast
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

CASES = {"gpt-4o": [(62, 0), (62, 1), (106, 1), (80, 0), (80, 2)],
         "sonnet-35-new": [(5, 5), (12, 4), (19, 0), (19, 1), (62, 5), (71, 7)]}
HASH = {
    "exchange_delivered_order_items": "d547d44b28e97513d4a15714d4bd2bbca13f76827bfe06b71e1b51a742f44489",
    "return_delivered_order_items": "7d92e8962c17e5fa9c8e3240d21e31fc1adf5e68100c92bb0f67e0a67ea5b7bf",
    "modify_pending_order_items": "f1a39d42e42c162dc961afa7f1b4d29c73c5a3710a3b9dff318a076213b6c858",
    "modify_pending_order_payment": "6c2d4c329fae0d66d50bd48cb6ae9520167137f8b20d3385fa407aa5b03d2fe5",
    "modify_pending_order_address": "8f23d24511078ca10818fac8501db358ad699584952233d696a695e78993d001",
}


def load(folder, name):
    src = (folder / "tools" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
    if sha256(src).hexdigest() != HASH[name]:
        raise ValueError("unexpected tool: " + name)
    fn, = (n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "invoke")
    fn.decorator_list = []
    ns = {"json": json}
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    return ns["invoke"]


def calls(row):
    for i, msg in enumerate(row["traj"]):
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            if fn["name"] in HASH:
                args = fn["arguments"]
                yield i, fn["name"], json.loads(args) if isinstance(args, str) else args


def alternatives(traj, i, args):
    """Use only keys in observed product/payment tables containing the original value."""
    for field in ("item_ids", "new_item_ids", "payment_method_id"):
        if field not in args:
            continue
        payment = field == "payment_method_id"
        source, table = (("get_user_details", "payment_methods") if payment
                         else ("get_product_details", "variants"))
        for pos, old in enumerate([args[field]] if payment else args[field]):
            for j in reversed(range(i)):
                if traj[j].get("name") != source:
                    continue
                choices = json.loads(traj[j]["content"])[table]
                if old not in choices:
                    continue
                for value in sorted(set(choices) - {old}):
                    changed = deepcopy(args)
                    if payment:
                        changed[field] = value
                    else:
                        changed[field][pos] = value
                    yield j, field, changed
                break


def inspect(row, data, tools):
    actions = row["info"]["task"]["actions"]
    plan = list(calls(row))
    goal = [(i, a["name"], a["kwargs"]) for i, a in enumerate(actions) if a["name"] in HASH]
    ids = {a["order_id"] for _, _, a in plan + goal}
    orders = {k: data["orders"][k] for k in ids}
    users = {v["user_id"]: data["users"][v["user_id"]] for v in orders.values()}

    def run(trace):
        db = dict(orders=deepcopy(orders), users=deepcopy(users), products=data["products"])
        events = {}
        for i, name, args in trace:
            before = deepcopy((db["orders"], db["users"]))
            result = tools[name](db, **deepcopy(args))
            events[i] = (before != (db["orders"], db["users"]), result)
        return (db["orders"], db["users"]), events

    target, reference = run(goal)
    actual, events = run(plan)
    info = row["info"]["reward_info"]
    text_ok = bool(info) and (not row["info"]["task"]["outputs"] or bool(info["info"]["r_outputs"]))
    if not text_ok:
        raise ValueError("not a fixed-text pass")
    counts = Counter()
    swap = None
    for i, name, args in plan:
        reply = row["traj"][i+1]
        if reply.get("name") != name or reply["content"] != events[i][1]:
            raise ValueError(f"original receipt mismatch: {row['task_id']}/{row['trial']} @ {i}")
        skipped, _ = run([step for step in plan if step[0] != i])
        for j, field, alt in alternatives(row["traj"], i, args):
            updated, seen = run([(k, n, alt if k == i else a) for k, n, a in plan])
            if (updated == target) == (actual == target):
                continue
            changed, result = seen[i]
            if result == events[i][1]:
                raise ValueError("inspect later reply divergence")
            if row["traj"][i+2]["role"] != "assistant":
                raise ValueError("restart is not a policy turn")
            if row["task_id"] == 80 and field == "new_item_ids":
                variants = json.loads(row["traj"][j]["content"])["variants"]
                old = variants[args[field][0]]["options"].copy()
                new = variants[alt[field][0]]["options"].copy()
                colors = old.pop("color"), new.pop("color")
                if old == new and set(colors) == {"red", "black"}:
                    swap = dict(colors=list(colors), write=changed, passed=updated == target)
            counts[i, j, field, events[i][0], changed, result.startswith("Error"),
                   updated == target, skipped == target] += 1
    return dict(published=int(row["reward"]), original=actual == target,
                reference_writes=len(reference),
                reference_errors=sum(v.startswith("Error") for _, v in reference.values()),
                color_swap=swap, interventions=[
        dict(call=i, source=j, field=f, original_write=old, replacement_write=new,
             replacement_error=err, replacement=alt, skip=skip, changed_reply=i+1,
             next_policy=i+2, count=n)
        for (i, j, f, old, new, err, alt, skip), n in sorted(counts.items())])


def audit(root):
    folder = root / "tau_bench/envs/retail"
    data = {k: json.loads((folder / "data" / (k + ".json")).read_text())
            for k in ("orders", "users", "products")}
    tools = {k: load(folder, k) for k in HASH}
    report = {}
    for model, cases in CASES.items():
        file = root / "historical_trajectories" / (model + "-retail.json")
        rows = {(r["task_id"], r["trial"]): r for r in json.loads(file.read_text())}
        for task, trial in cases:
            report[f"{model}/{task}/{trial}"] = inspect(rows[task, trial], data, tools)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
