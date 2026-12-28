"""Read the pinned public tau-bench log locally. Never output customer content."""

import argparse
from collections import Counter
import json
from pathlib import Path

TOOLS = {"return_delivered_order_items", "exchange_delivered_order_items"}


def key(name, args):
    old = args["item_ids"]
    new = args.get("new_item_ids", [""] * len(old))
    pairs = tuple(sorted(zip(old, new, strict=True)))
    return name, args["order_id"], pairs, args["payment_method_id"]


def calls(traj):
    for i, turn in enumerate(traj):
        for call in turn.get("tool_calls") or []:
            fn = call["function"]
            if fn["name"] in TOOLS:
                yield i, call["id"], fn["name"], json.loads(fn["arguments"])


def audit(rows):
    matched, raw, failed, all_attempts = [], [], [], []
    first_by_user = {}
    task58, task0 = [], []
    for sample in rows:
        task = sample["info"]["task"]
        refs = [a for a in task["actions"] if a["name"] in TOOLS]
        turns = sample["traj"]
        actions = list(calls(turns))
        task_id, trial = sample["task_id"], sample["trial"]
        if task_id == 58:
            task58.append((trial, sample["reward"], len(actions),
                           [len(a[3]["item_ids"]) for a in actions]))
        if trial == 0 and sample["reward"] and refs and actions:
            first = refs[0]
            _, _, name, args = actions[0]
            if (first["name"], first["kwargs"]) == (name, args):
                raw.append(task["user_id"])
            if key(first["name"], first["kwargs"]) == key(name, args):
                matched.append(task["user_id"])
                first_by_user.setdefault(task["user_id"], task_id)
        # Pair tool calls with returns by ID. Do not infer commitment from an
        # assistant sentence, a missing result, or a different order's result.
        returns = {t["tool_call_id"]: (j, t) for j, t in enumerate(turns)
                   if t["role"] == "tool" and "tool_call_id" in t}
        accepted = {}
        for i, cid, name, args in actions:
            ref = args["order_id"]
            result = returns.get(cid)
            if not result or result[0] <= i or result[1].get("name") != name:
                continue
            j, msg = result
            text = msg["content"]
            if (task_id, trial) == (0, 2):
                task0.append((i, j, name, text.startswith("Error")))
            if ref in accepted and accepted[ref] < i:
                all_attempts.append((task_id, trial))
                if text.startswith("Error"):
                    failed.append((task_id, trial))
            if not text.startswith("Error"):
                value = json.loads(text)
                if value["order_id"] == ref and value["status"] in (
                        "exchange requested", "return requested"):
                    accepted[ref] = j
    return {"rows": len(rows), "tasks": len({s["task_id"] for s in rows}),
            "exact_first_args": [len(raw), len(set(raw))],
            "aligned_first_task_ids": list(first_by_user.values()),
            "aligned_first_args": [len(matched), len(set(matched))],
            "task_58_trial_reward_calls_sizes": sorted(task58),
            "task_0_trial_2_call_response_operation_error": task0,
            "later_attempts_same_order": len(all_attempts),
            "later_errors_same_order": len(failed),
            "affected_task_trials": sorted(Counter(failed).items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.log.read_text(encoding="utf-8")))))
