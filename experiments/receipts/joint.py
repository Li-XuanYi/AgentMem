"""Two selectable references and four action masks, on disjoint retail fixtures."""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import argparse

if __package__:
    from .adapter import classify, packet
    from .diagnose import analyze
    from .compiler import Trial, compile_program, conflict, shared_rule
    from .replay import Sandbox, requests
else:
    from adapter import classify, packet
    from diagnose import analyze
    from compiler import Trial, compile_program, conflict, shared_rule
    from replay import Sandbox, requests


KEYS = tuple("".join(z) for z in product("PDU", repeat=2) if z != ("U", "U"))
SLOTS = (0, 1)


def worlds():
    for key in KEYS:
        for actual in product(*("PD" if k == "U" else k for k in key)):
            yield key, actual


def plan(pair, mask):
    return [r for i, r in enumerate(pair) if mask & (1 << i)]


def prepare(sim, pair, actual):
    db = sim.fresh(pair)
    for request, status in zip(pair, actual, strict=True):
        if status == "D":
            sim.apply(db, request)
    return db


def minimal_success(row):
    """Keep successful masks with no strictly smaller successful subplan."""
    good = [a for a, win in enumerate(row.rewards) if win]
    keep = tuple(int(a in good and not any(b != a and (a & b) == b for b in good))
                 for a in range(len(row.rewards)))
    return Trial(row.observed, row.replies, keep)


def outcomes(sim, pair):
    """Training only. Same two fixed requests throughout a calibration block."""
    goal = prepare(sim, pair, "DD")["orders"]
    tables = {"clean": [], "terminal": []}
    for key, actual in worlds():
        db = prepare(sim, pair, actual)
        replies = tuple(classify(req, json.loads(sim.read_order(db, req["order_id"])))
                        for req in pair)
        scores = [sim.score(prepare(sim, pair, actual), goal, plan(pair, m), "approved")
                  for m in range(4)]
        for metric in tables:
            tables[metric].append(Trial(key, replies, tuple(s[metric] for s in scores)))
    tables["minimal"] = [minimal_success(row) for row in tables["terminal"]]
    return tables


def encode(method, key, compiled):
    if method in compiled:
        return compiled[method].encode[key]
    if method == "compact_ledger":
        # Use the uncertain position if there is one, else read order 0.
        query = 1 if key[1] == "U" else 0
        return 2 * query + int(key[1 - query] == "P")
    return KEYS.index(key)


def choose(method, packet_bytes, compiled, lookup):
    """The decoder has no access to key, actual outcome, or evaluator order IDs."""
    pair, code = json.loads(packet_bytes)
    refs = [p["order_id"] for p in pair]
    if method in compiled:
        result = compiled[method].resume(code, refs, lookup)
        return None if result is None else plan(pair, result)
    if method == "compact_ledger":
        slot, other_pending = divmod(code, 2)
        mask = other_pending << (1 - slot)
    else:
        key = KEYS[code]
        mask = sum((c == "P") << i for i, c in enumerate(key))
        if "U" not in key:
            return plan(pair, mask)
        slot = key.index("U")
        if method == "first_only" and slot != 0:
            return None
    reply = lookup(refs[slot])
    if reply not in ("open", "accepted"):
        return None
    return plan(pair, mask | (int(reply == "open") << slot))


def check_programs(sim, pair, compiled, totals):
    goal = prepare(sim, pair, "DD")["orders"]
    for key, actual in worlds():
        for method, stats in totals.items():
            db = prepare(sim, pair, actual)
            mem = packet([pair, encode(method, key, compiled)])
            stats["payload_peak"] = max(stats["payload_peak"], len(mem))
            used = []

            def lookup(ref):
                if used:
                    raise ValueError("query limit exceeded")
                used.append(ref)
                response = sim.read_order(db, ref)
                stats["reply_bytes"] += len(response.encode())
                stats["ref_bytes"] += len(packet(ref))
                # Normalization uses only retained request parameters.
                saved, _ = json.loads(mem)
                req = next(r for r in saved if r["order_id"] == ref)
                stats["reads_" + str(saved.index(req))] += 1
                return classify(req, json.loads(response))

            actions = choose(method, mem, compiled, lookup)
            stats.update(sim.score(db, goal, actions or [], "approved", actions is None))
            stats["scenarios"] += 1


def swaps(rows, return_rows=False):
    """Exhaustively flip assignment within matched hidden-outcome pairs."""
    uncertain = [k for k in KEYS if "U" in k]
    for bits in product((0, 1), repeat=len(uncertain)):
        altered = list(rows)
        for key, bit in zip(uncertain, bits):
            if bit:
                i, j = [i for i, r in enumerate(rows) if r.observed == key]
                for first, second in ((i, j), (j, i)):
                    a, b = rows[first], rows[second]
                    altered[first] = Trial(a.observed, a.replies, b.rewards)
        value = altered if return_rows else compile_program(altered, SLOTS, cap=8, prefer_reads=True)
        yield "".join(map(str, bits)), value


def experiment(folder):
    sim = Sandbox(folder)
    train = requests(folder, "train", 83)
    train_user = sim.source["orders"][train[0]["order_id"]]["user_id"]
    tables = outcomes(sim, train)
    clean = tables["clean"]
    # Independent of the DP, find a minimal conflict and verify every proper pair.
    triangle = [r for r in clean if r.observed in ("DP", "PD", "PP")]
    witness = conflict(triangle, SLOTS)
    pairwise = all(shared_rule(p, SLOTS) is not None for p in combinations(triangle, 2))
    compiled = {
        "terminal": compile_program(tables["terminal"], SLOTS, cap=8, prefer_reads=True),
        "minimal": compile_program(tables["minimal"], SLOTS, cap=8, prefer_reads=True),
        "few_codes": compile_program(clean, SLOTS),
        "few_reads": compile_program(clean, SLOTS, cap=8, prefer_reads=True),
    }
    if any(p is None for p in compiled.values()):
        raise ValueError("unexpected infeasible table")
    swapped = dict(swaps(tables["minimal"]))
    if swapped["0000"] != compiled["minimal"] or None in swapped.values():
        raise ValueError("invalid paired control")
    swap_totals = {name: Counter() for name in swapped}
    totals = {name: Counter() for name in (*compiled, "first_only", "compact_ledger", "ledger")}
    users = {train_user}
    fixtures = []
    # All test tasks with two separate exchange orders and one item in each.
    for idx in range(115):
        pair = requests(folder, "test", idx)
        if len(pair) != 2 or any(len(p["item_ids"]) != 1 for p in pair):
            continue
        if pair[0]["order_id"] == pair[1]["order_id"]:
            continue
        user, = {sim.source["orders"][p["order_id"]]["user_id"] for p in pair}
        if user in users:
            raise ValueError("unexpected user overlap")
        users.add(user)
        fixtures.append(idx)
        check_programs(sim, pair, compiled, totals)
        check_programs(sim, pair, swapped, swap_totals)
    return {"diagnostics": analyze(tables["minimal"], KEYS, swaps),
            "minimal_agrees_with_clean": tables["minimal"] == clean,
            "matched_swaps_resolved": {k: v["resolved"] for k, v in swap_totals.items()},
            "test_ids": fixtures, "pairwise_feasible": pairwise,
            "minimal_conflict": witness,
            "single_slot_feasible": [compile_program(clean, (i,)) is not None for i in SLOTS],
            "code_counts": {name: len(p.rules) for name, p in compiled.items()},
            "table_bytes": {name: len(p.payload()) for name, p in compiled.items()},
            "results": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("retail", type=Path)
    print(json.dumps(experiment(parser.parse_args().retail), indent=2))
