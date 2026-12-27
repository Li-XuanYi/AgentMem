"""Two live orders. The evaluator runs pinned tools locally, never real requests."""

from collections import Counter
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path

from experiments.receipts.adapter import classify, packet
from experiments.receipts.replay import Sandbox, requests
from experiments.switches.retail_env import FIXTURES
from .finite import fit, step

# Visible symbols at first handoff, not oracle outcomes. "w" is a legal
# pre-dispatch withdrawal. "d" means a matched confirmed tool receipt.
SYMBOLS = ("p", "d", "w")
ACTIONS = list(product((0, 1), repeat=2))
STATES = list(product(SYMBOLS, repeat=2))


def moves():
    out = {}
    for j, kind in product((0, 1), ("cancel", "confirm", "refresh")):
        change = {}
        for s in STATES:
            if s[j] == "p" or (s[j] == "d" and kind == "refresh"):
                t = list(s)
                t[j] = "w" if kind == "cancel" else "d"
                change[s] = tuple(t)
        out[j, kind] = change
    return out


def bank(sim, pair):
    """Precompute both orders and the outcomes of the four action plans."""
    results, current = {}, {}
    for s in STATES:
        db, goal = sim.fresh(pair), sim.fresh(pair)
        for req, symbol in zip(pair, s):
            if symbol == "d":
                reply = sim.apply(db, req)
                assert classify(req, reply) == "accepted"
            if symbol != "w":
                sim.apply(goal, req)
        current[s] = [sim.read_order(db, req["order_id"]) for req in pair]
        plans = []
        for action in ACTIONS:
            plan = [a for a, bit in zip(pair, action) if bit]
            branch = {**db, "orders": deepcopy(db["orders"])}
            result = sim.score(branch, goal["orders"], plan,
                               "withdrawn" if "w" in s else "approved")
            plans.append(result)
        results[s] = plans
    return results, current


def assess(pair, scores, current, program, s, update, late, mode, allow=True):
    _, code, decoder, trans = program
    metrics = Counter()
    memory = packet([pair, code[s]])
    metrics["payload"] = len(memory)
    saved, z = json.loads(memory)

    def lookup(j, state, channel, phase):
        # History channel is a simulated trusted event snapshot. Order reads
        # come from the two real pinned tools. No freshness bit is returned.
        metrics[phase+"_reads"] += 1
        req = saved[j]
        metrics["input_bytes"] += len(packet(req["order_id"]))
        if channel == "history":
            response = packet([req["order_id"], state[j]])
            metrics["reply_bytes"] += len(response)
            return json.loads(response)[1]
        source = ("p", "p") if channel == "stale" else state
        response = current[source][j]
        metrics["reply_bytes"] += len(response.encode())
        return {"accepted": "d", "open": "p"}.get(classify(req, json.loads(response)))

    t = s
    if update is not None:
        t = moves()[update][s]
        z = step(trans, z, update, lambda j: lookup(j, s, "history", "guard") if allow else None)
        saved, z = json.loads(packet([saved, z]))
    if z is None:
        metrics["unresolved"] = 1
        return metrics
    if mode == "full":
        plan = decoder[z]
    else:
        hint = lookup(late, t, mode, "late")
        if (z, late, hint) not in decoder:
            metrics["contradiction"] = 1
        plan = decoder.get((z, late, hint), decoder[z])
    x = scores[t][plan]
    for k in ("clean", "terminal", "omitted", "duplicate_attempts", "wrong_withdrawal"):
        metrics[k] = x[k]
    metrics["solved"] = int(x["clean"] and not x["duplicate_attempts"])
    return metrics


def run():
    root = Path(os.environ["AGENTMEM_TAU_RETAIL"])
    sim = Sandbox(root)
    training = requests(root, *FIXTURES[0])
    records, _ = bank(sim, training)
    rewards = {s: [int(x["clean"] and not x["duplicate_attempts"]) for x in outcomes]
               for s, outcomes in records.items()}
    op = moves()
    prog = fit(rewards, op)
    # Deliberately strong controls. A full decision ledger encodes 4 plans.
    full_code = {s: row.index(1) for s, row in rewards.items()}
    full = list(fit(rewards, op, fixed=full_code))
    full[2] = {p: p for p in range(4)}
    direct = fit(rewards, op, fixed={s: ACTIONS[p][0] for s, p in full_code.items()})
    fixed = fit(rewards, op, fixed={s: int(ACTIONS[p][0] == ACTIONS[p][1])
                                   for s, p in full_code.items()})
    tables = {}
    for split, task in FIXTURES[1:]:
        pair = requests(root, split, task)
        assert len(pair) == 2 and len({r["order_id"] for r in pair}) == 2
        scores, current = bank(sim, pair)
        for kind in ("none", "confirm", "cancel", "refresh"):
            changes = [(None, s) for s in STATES] if kind == "none" else [
                (ev, s) for ev, rule in op.items() if ev[1] == kind for s in rule]
            for mode in ("history", "order", "stale"):
                key = kind+"/"+mode
                totals = tables.setdefault(key, {})
                for (event, s), late in product(changes, (0, 1)):
                    reference = assess(pair, scores, current, direct, s, event, late, mode)
                    for name, policy in (("direct", direct), ("learned", prog),
                                         ("fixed_relation", fixed), ("no_guard", prog),
                                         ("two_bits", full)):
                        stats = totals.setdefault(name, Counter())
                        row = assess(pair, scores, current, policy, s, event, late,
                                     "full" if name == "two_bits" else mode,
                                     allow=name != "no_guard")
                        stats["n"] += 1
                        stats["peak_bytes"] = max(stats["peak_bytes"], row.pop("payload"))
                        stats["regressed"] += int(reference["solved"] and not row["solved"])
                        stats["rescued"] += int(not reference["solved"] and row["solved"])
                        stats.update(row)
    # Abstract table size with one byte per table value and a fixed enumeration.
    def lengths(policy):
        _, w, dec, trans = policy
        # Transition records store a guard ID and a value per possible reply.
        return len(w) + len(dec) + sum(1+len(t) for _, t in trans.values())
    return {"train": {"rollouts": 36, "states": 9, "codes": list(prog[1].values()),
                      "labels_in_order": sorted(STATES), "fitted": prog[0],
                      "transition_rows_with_guard": sum(j is not None for j, _ in prog[3].values()),
                      "table_values": {k: lengths(p) for k, p in
                                       (("direct", direct), ("learned", prog), ("two_bits", full))}},
            "test": tables}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
