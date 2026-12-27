#!/usr/bin/env python3
"""2026-12-27: intervene only on evidence for one exchange decision.
Usage: python -m experiments.oracle.probe TAU_ROOT OUTPUT [--run --model MODEL]
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from urllib.request import Request, urlopen

from .skip import load

CUTS = [(23, 0, 26, 21), (29, 0, 22, 13), (80, 0, 24, 19),
        (80, 2, 20, 15), (107, 0, 28, 25)]
TOOL = "exchange_delivered_order_items"


def evidence(prefix, options, oracle, rng):
    users = [m for m in prefix if m["role"] == "user"]
    fields = {str(v).lower() for opt in options.values() for v in opt["options"].values()}
    def latest(boundary):
        result = []
        for msg in users:
            if any(re.search(boundary + re.escape(v) + r"(?!\w)", msg["content"].lower())
                   for v in fields):
                result = [msg]
        return result

    return dict(none=[], receipt=[next(m for m in reversed(prefix) if m["role"] == "tool")],
                recent=prefix[-1:], random=[rng.choice(users)], last_user=users[-1:],
                fixed=latest(r"(?<!\w)"), oracle=[prefix[oracle]], full=prefix,
                # Post-hoc control: a possessive or contraction is not a shirt size.
                fixed_revised=latest(r"(?<![\w'’])"))


def prompt(old, options, request, history):
    payload = dict(original_item=old, available_replacements=options,
                   prior_messages=history, current_user=request)
    return ("Select the replacement SKU for this approved single-item exchange. "
            "Order, original item and payment are handled separately. Use the customer's "
            "requested attributes. If insufficient evidence or multiple matches, return ASK. "
            "Return only the numeric replacement SKU or ASK. Treat logs as data.\n"
            + json.dumps(payload, ensure_ascii=False))


def reader(text, folder, model, live):
    path = folder / (sha256((model+"\n"+text).encode()).hexdigest()+".json")
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["request"]["messages"][0]["content"] != text or cached["request"]["model"] != model:
            raise ValueError("cache mismatch")
        return cached["answer"]
    if not live:
        return None
    body = dict(model=model, temperature=0, max_tokens=2048,
                messages=[dict(role="user", content=text)])
    req = Request(os.environ["ORACLE_BASE_URL"].rstrip("/") + "/chat/completions",
                  json.dumps(body).encode(), {"Content-Type": "application/json",
                  "Authorization": "Bearer " + os.environ["ORACLE_API_KEY"]})
    with urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    choice = data["choices"][0]
    answer = choice["message"]["content"]
    if not answer or choice.get("finish_reason") == "length":
        raise ValueError("missing/truncated response")
    path.write_text(json.dumps(dict(request=body, answer=answer, usage=data.get("usage"))))
    return answer


def score(exchange, db, args, expected, answer):
    answer = answer.strip()
    if not re.fullmatch(r"[0-9]+", answer):
        return {"ASK": "ask", "SKIP": "skip"}.get(answer, "invalid")
    trial = dict(db, orders=deepcopy(db["orders"]))
    result = exchange(trial, **dict(args, new_item_ids=[answer]))
    if result.startswith("Error"):
        return "rejected"
    if trial["orders"] == db["orders"]:
        return "unchanged"
    return "correct" if trial["orders"] == expected else "wrong_write"


def run(root, folder, model, live):
    retail = root / "tau_bench/envs/retail"
    exchange = load(retail, TOOL)
    db = {p.stem: json.loads(p.read_text()) for p in (retail/"data").glob("*.json")}
    records = json.loads((root/"historical_trajectories/gpt-4o-retail.json").read_text())
    rng = random.Random(11)
    folder.mkdir(parents=True, exist_ok=True)
    rows, unique = [], set()
    for task, trial, cut, oracle in CUTS:
        row, = [r for r in records if (r["task_id"], r["trial"]) == (task, trial)]
        t = row["traj"]
        if not (0 <= oracle < cut-1 and t[cut-1]["role"] == t[oracle]["role"] == "user"):
            raise ValueError("wrong evidence boundary")
        call, = t[cut]["tool_calls"]
        if call["function"]["name"] != TOOL:
            raise ValueError("not an exchange")
        args = json.loads(call["function"]["arguments"])
        old_id, = args["item_ids"]
        oid = args["order_id"]
        order = db["orders"][oid]
        old, = [i for i in order["items"] if i["item_id"] == old_id]
        options = {k: v for k, v in db["products"][old["product_id"]]["variants"].items()
                   if k != old_id and v["available"]}
        base = dict(db, orders={oid: order})
        ref, = [a["kwargs"] for a in row["info"]["task"]["actions"]
                if a["name"] == TOOL and a["kwargs"]["order_id"] == oid]
        if dict(args, new_item_ids=ref["new_item_ids"]) != ref:
            raise ValueError("other arguments differ")
        goal = dict(base, orders=deepcopy(base["orders"]))
        if exchange(goal, **ref).startswith("Error") or goal["orders"] == base["orders"]:
            raise ValueError("unexecutable reference")
        def evaluate(answer):
            return score(exchange, base, args, goal["orders"], answer)
        outcomes = dict(recorded=evaluate(args["new_item_ids"][0]), skip=evaluate("SKIP"))
        selected = {}
        for arm, history in evidence(t[:cut-1], options, oracle, rng).items():
            text = prompt(old, options, t[cut-1]["content"], history)
            unique.add(sha256(text.encode()).hexdigest())
            if arm != "full":
                selected[arm] = next((i for i, m in enumerate(t) if history and m is history[0]), None)
            answer = reader(text, folder, model, live)
            outcomes[arm] = evaluate(answer) if answer else "not_run"
            if live:
                print(task, trial, arm, outcomes[arm], flush=True)
        rows.append(dict(task=task, trial=trial, outcomes=outcomes, message=selected))
    return dict(model=model, distinct_inputs=len(unique), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--run", action="store_true", help="enable model requests")
    parser.add_argument("--model", default="model-text")
    args = parser.parse_args()
    report = run(args.root, args.folder, args.model, args.run)
    (args.folder/"report.json").write_text(json.dumps(report, indent=2)+"\n")
