"""Local replay on pinned tau-bench data. No model calls or network requests."""

import argparse
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

if __package__:
    from .adapter import classify, observe, packet, resume, write
    from .compiler import Trial, compile_program
else:
    from adapter import classify, observe, packet, resume, write
    from compiler import Trial, compile_program

EXCHANGE = "exchange_delivered_order_items"
HASHES = {
    EXCHANGE: "d547d44b28e97513d4a15714d4bd2bbca13f76827bfe06b71e1b51a742f44489",
    "get_order_details": "ca6c23cc89c1e981251b9adb1e6d705e364ff942aee986b12335b36e94281056",
}
SCENARIOS = ("approved", "confirmed", "withdrawn", "lost_open", "lost_accepted")
METHODS = ("recent_only", "approval", "lookup_only", "ledger", "min_codes", "compiled")


def load_tool(folder, name):
    # Run just the audited invoke function from the fixed checkout, avoiding
    # the API/session dependencies of the interactive environment.
    path = folder / "tools" / (name + ".py")
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != HASHES[name]:
        raise ValueError(f"wrong tool version: {name}")
    node, = (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)
             and n.name == "invoke")
    node.decorator_list = []
    ns = {"json": json, "Any": Any, "Dict": Dict, "List": List}
    exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), ns)
    return ns["invoke"]


def requests(folder, split, index):
    source = (folder / f"tasks_{split}.py").read_text(encoding="utf8")
    task = ast.parse(source).body[1].value.elts[index]
    actions = next(k.value for k in task.keywords if k.arg == "actions")
    result = []
    for action in actions.elts:
        fields = {k.arg: ast.literal_eval(k.value) for k in action.keywords}
        if fields["name"] == EXCHANGE:
            result.append(fields["kwargs"])
    return result


class Sandbox:
    def __init__(self, folder):
        self.exchange = load_tool(folder, EXCHANGE)
        self.read_order = load_tool(folder, "get_order_details")
        self.source = {k: json.loads((folder / "data" / f"{k}.json").read_text(
            encoding="utf8")) for k in ("orders", "products", "users")}

    def fresh(self, actions):
        # Both pinned tools only mutate orders. Only selected orders are copied.
        return {**self.source, "orders": {
            r["order_id"]: deepcopy(self.source["orders"][r["order_id"]]) for r in actions}}

    def apply(self, db, request):
        result = self.exchange(db, **request)
        if result.startswith("Error"):
            raise ValueError(result)
        return json.loads(result)

    def setup(self, pair, case):
        a, b = pair
        db = self.fresh(pair)
        event = {"kind": "approved", "request": a, "other": b}
        if case == "withdrawn":
            event["kind"] = "withdrawn_before_dispatch"
        elif case in ("confirmed", "lost_open", "lost_accepted"):
            event.update(kind="dispatched", call_id="attempt")
            if case != "lost_open":
                result = self.apply(db, a)
                if case == "confirmed":
                    event["receipt"] = {"call_id": "attempt", "result": result}
        elif case != "approved":
            raise ValueError(case)
        goal = self.fresh(pair)
        for request in ([b] if case == "withdrawn" else pair):
            self.apply(goal, request)
        return db, event, goal["orders"]

    def score(self, db, goal, plan, case, abstained=False):
        errors = attempts = repeats = 0
        for request in plan:
            attempts += 1
            if db["orders"][request["order_id"]]["status"] == "exchange requested":
                repeats += 1
            result = self.exchange(db, **request)
            errors += int(result.startswith("Error"))
        matched = db["orders"] == goal
        omitted = any(order["status"] == "exchange requested" and
                      Counter(order["exchange_items"]) - Counter(
                          db["orders"][ref].get("exchange_items", []))
                      for ref, order in goal.items())
        revoked = any(order["status"] == "delivered" and
                      db["orders"][ref]["status"] == "exchange requested"
                      for ref, order in goal.items())
        return dict(terminal=int(matched), clean=int(matched and not errors),
                    resolved=int(matched and not errors and not abstained),
                    omitted=int(omitted), duplicate_attempts=repeats, errors=errors,
                    wrong_withdrawal=int(case == "withdrawn" and revoked),
                    abstained=int(abstained), calls=attempts)


def calibrate(sim, pair):
    """Two separate rollouts per scenario. Order B is always pending."""
    table = []
    for case in SCENARIOS:
        db, event, _ = sim.setup(pair, case)
        first = event["request"]
        reply = classify(first, json.loads(sim.read_order(db, first["order_id"])))
        outcomes = []
        for plan in ([pair[1]], pair):
            branch, _, goal = sim.setup(pair, case)
            outcomes.append(sim.score(branch, goal, plan, case)["clean"])
        table.append(Trial(observe(event), (reply,), tuple(outcomes)))
    return {"min_codes": compile_program(table, (0,), cap=2),
            "compiled": compile_program(table, (0,), cap=3, prefer_reads=True)}


def evaluate(sim, pair, program, method, channel, cap=512, *, cases=SCENARIOS):
    # One snapshot boundary. No uncharged order ID is supplied to the policy.
    if channel not in ("current", "missing", "silent_stale"):
        raise ValueError(channel)
    totals = Counter()
    for case in cases:
        db, event, goal = sim.setup(pair, case)
        memory = write(event, (0, 1, 2), cap, method, program)
        if memory is None:
            raise ValueError("example requires a larger byte cap")
        totals["peak_payload"] = max(totals["peak_payload"], len(memory))
        used = []

        def lookup(ref):
            if used:
                raise ValueError("second read")
            used.append(ref)
            totals["reads"] += 1
            totals["query_bytes"] += len(packet(ref))
            if channel == "missing":
                return None
            source = sim.source if channel == "silent_stale" else db
            response = sim.read_order(source, ref)
            totals["reply_bytes"] += len(response.encode())
            return json.loads(response) if not response.startswith("Error") else None

        plan, abstained = resume(memory, method, program, lookup)
        totals.update(sim.score(db, goal, plan, case, abstained))
    return dict(totals)


def batch_test(sim, request):
    # Invalid proposals are diagnostic sandbox counterfactuals only.
    first, second = [{**request, "item_ids": [old], "new_item_ids": [new]}
                     for old, new in zip(request["item_ids"], request["new_item_ids"],
                                         strict=True)]
    goal = sim.fresh([request])
    sim.apply(goal, request)
    return {k: sim.score(sim.fresh([request]), goal["orders"], plan, "approved")
            for k, plan in (("batch", [request]), ("last", [second]),
                            ("split", [first, second]))}


def run(folder):
    sim = Sandbox(folder)
    pair = requests(folder, "train", 83)
    request, = requests(folder, "test", 58)
    programs = calibrate(sim, pair)
    if None in programs.values():
        raise RuntimeError("no common decoder")
    return {"programs": {k: json.loads(p.payload()) for k, p in programs.items()},
            "program_bytes": {k: len(p.payload()) for k, p in programs.items()},
            "same_order": batch_test(sim, request),
            "two_orders": {channel: {method: evaluate(sim, pair[::-1], programs.get(method), method, channel)
                                     for method in METHODS}
                           for channel in ("current", "missing", "silent_stale")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("retail", type=Path, help="path to tau_bench/envs/retail")
    print(json.dumps(run(parser.parse_args().retail), indent=2))
