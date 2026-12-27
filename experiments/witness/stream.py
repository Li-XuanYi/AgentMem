"""Streaming replay. At every read boundary only a bounded byte string survives.

Program, selected field names, order alternatives and projected facts count.
A shared interpreter, current tool result, task's last question and temporary
decode buffers do not. No external memory, no IDs exported. This is a
conditional argument probe; the actor is given replacement IDs at read time.
"""

from collections import Counter
from itertools import combinations
from random import Random
from struct import pack, unpack_from
from zlib import compress, decompress
import json

from . import bindings as b
from .project import alias_test, coarsen, joint, project
from .flow import Edge, Receipt, Rule, compile_rule, marginal, receipt


def dump(value):
    return compress(json.dumps(value, separators=(",", ":")).encode(), 9)


def load(value):
    return json.loads(decompress(value))


def flatten(e):
    # Fixed depth 3. Remove the prior 'any cue seen' indicator.
    def clock(v):
        return v if v < 2 else v//2+1
    return Edge(clock(e.u), clock(e.v), e.event)


def learn(bank, mode):
    if mode != "clock":
        return b.fit(bank, exact=mode == "single")
    edges = [Receipt(flatten(row.edge), 3, row.vote) for row in bank]
    counts = marginal(edges)
    for item in edges:
        counts.setdefault(b.flip(item.edge), [0, 0])[1-item.vote] += 3
    return compile_rule(counts, support=[flatten(e) for e in b.trace([(), (), ()])])


def program(rule, schema, mode):
    keep = b.selected(rule)
    dictionary = [(v, k) for k, v in schema.items() if v in keep]
    if mode == "nearest":
        return dump([mode, dictionary, [], []])
    writes = sorted((e.u, e.v, e.event, value) for e, value in rule.writes.items())
    return dump([mode, dictionary, sorted(rule.inside), writes])


def manual(schema):
    # Human-selected shortcut on the same wire format, charged in full.
    keep = {("get_order_details", "order_id", "items", "[]", "product_id"),
            ("get_product_details", "product_id", "variants", "*", "item_id")}
    return dump(["nearest", [(i, k) for k, i in schema.items() if k in keep], [], []])


def start(code, limit):
    buf = pack(">H", len(code)) + code + dump([[], []])
    return buf if len(buf) <= limit else b"\x00\x00"


def unpack(buf):
    size, = unpack_from(">H", buf)
    if not size:
        return b"", ([buf[2:].decode()] if len(buf) > 2 else []), []
    return buf[2:2+size], *load(buf[2+size:])


def append(buf, observation, limit):
    code, ids, facts = unpack(buf)
    _, tool, result = observation
    if tool == "get_order_details":
        current = result["order_id"]
        ids = [current] + [x for x in ids if x != current]
    if code:
        keys = {tuple(k): i for i, k in load(code)[1]}
        table = dict.fromkeys(map(tuple, facts))
        for k, x, y in sorted(b.arcs([observation])):
            if k in keys:
                edge = (keys[k], x, y)
                table.pop(edge, None)
                table[edge] = None
        rows = list(table)
        # Exponential eviction in batches when an observation is large.
        skip = 0
        while True:
            new = pack(">H", len(code)) + code + dump([ids, rows[skip:]])
            if len(new) <= limit:
                return new
            if skip == len(rows):
                break
            skip = min(len(rows), skip + max(1, (len(rows)-skip)//8))
    # Irreversible recency fallback if even the empty projection won't fit.
    new = b"\x00\x00" + (ids[0].encode() if ids else b"")
    if len(new) > limit:
        raise ValueError("budget insufficient even for fallback")
    return new


def answer(buf, query):
    code, ids, facts = unpack(buf)
    if not code:
        return ids[0]
    mode, dictionary, inside, writes = load(code)
    graph, _ = b.graph_of(facts, {i: i for i, _ in dictionary})
    row = b.Example(0, 0, set(), query, ids, -1, False)
    if mode == "nearest":
        return ids[b.closest_paths(graph, row, 3)]
    rule = Rule(frozenset(inside), {Edge(u, v, e): a for u, v, e, a in writes}, 0, {})
    scores = [0]*len(ids)
    for i, j in combinations(range(len(ids)), 2):
        path = b.trace(b.evidence(graph, query, (ids[i], ids[j]), 3))
        if mode == "clock":
            path = map(flatten, path)
        scores[(i, j)[rule.decide(path)]] += 1
    return ids[max(range(len(ids)), key=scores.__getitem__)]


def replay(code, observations, limit):
    state = start(code, limit)
    peak = len(state)
    for observation in observations:
        state = append(state, observation, limit)
        peak = max(peak, len(state))
    assert peak <= limit
    return state, peak


def run(path, seeds=10, budgets=(256, 512, 1024)):
    rows = [r for r in b.extract(path, broad=True) if r["strict"]]
    data = b.corpus(path)
    assert len(rows) == len(data)
    history = {id(r): x["history"] for r, x in zip(data, rows)}
    modes = ("learn", "single", "nearest", "clock", "project", "project_nearest",
             "joint", "joint_nearest", "manual", "permuted", "permuted_nearest",
             "permuted_readout")
    diagnostics = [Counter() for _ in range(seeds)]
    totals = {(limit, mode): [Counter() for _ in range(seeds)]
              for limit in budgets for mode in modes}
    for group, schema, train, test in b.folds(data, 3):
        cache = {}
        for seed in range(seeds):
            rng = Random(seed*1000+group)
            bank = []
            for r, choices in train:
                pair = b.pick(r, rng)
                a = rng.randrange(2)
                bank.append(receipt(choices[pair], a, int(pair[a] == r.gold), rng))
            full_rule = learn(bank, "learn")
            old = b.selected(full_rule)
            projected, small, labels = project(full_rule, bank,
                                               lambda rule: len(program(rule, schema, "learn")))
            chosen, keys = joint(bank, lambda rule: len(program(rule, schema, "learn")))
            assert keys == b.selected(chosen)
            assert chosen.bound == full_rule.bound
            votes = [row.vote for row in bank]
            rng.shuffle(votes)
            null = [Receipt(row.edge, row.weight, vote) for row, vote in zip(bank, votes)]

            def cost(rule):
                return len(program(rule, schema, "learn"))

            null_rule = learn(null, "learn")
            control = project(null_rule, null, cost)[0]
            # Preserve the learned state split and fields. Only re-vote the
            # write labels. Re-encode each program and charge its actual size.
            counts = marginal(null)
            for row in null:
                counts.setdefault(b.flip(row.edge), [0, 0])[1-row.vote] += row.weight
            projected_null = coarsen(counts, small)
            writes = {}
            for e in projected.writes:
                left, right = projected_null.get(e, [0, 0])
                writes[e] = int(right > left)
            readout = Rule(projected.inside, writes, 0, {})
            diag = diagnostics[seed]
            diag["permuted_over12"] += int(len(b.selected(null_rule)) > 12)
            diag["joint_fields"] += len(keys)
            diag["folds"] += 1
            diag["smaller"] += int(len(old) > len(small))
            diag["source_fields"] += len(old)
            diag["target_fields"] += len(small)
            for mode in modes:
                if mode.startswith("permuted"):
                    policy = readout if mode == "permuted_readout" else control
                    reader = "nearest" if mode.endswith("_nearest") else "learn"
                elif mode.startswith(("project", "joint")):
                    policy = projected if mode.startswith("project") else chosen
                    reader = "nearest" if mode.endswith("_nearest") else "learn"
                elif mode == "manual":
                    policy, reader = None, mode
                else:
                    policy = learn(bank, mode)
                    reader = mode
                code = manual(schema) if mode == "manual" else program(policy, schema, reader)
                for limit in budgets:
                    c = totals[limit, mode][seed]
                    for r, _, _, _ in test:
                        key = (code, limit, id(r))
                        if key not in cache:
                            # No test target, candidate index or query reaches the writer.
                            buf, peak = replay(code, history[id(r)], limit)
                            cache[key] = (answer(buf, r.query), peak, bool(unpack(buf)[0]))
                        y, peak, active = cache[key]
                        correct = y == r.ids[r.gold]
                        c["n"] += 1
                        c["hits"] += int(correct)
                        c["fixed"] += int(correct and r.gold != 0)
                        c["regressed"] += int(not correct and r.gold == 0)
                        c["fallback"] += int(not active)
                        c["peak"] = max(peak, c["peak"])
            # Offline audit of every pair, isolated from serving and fit.
            for r, full, _, _ in test:
                labels_test = [e.event for pair in combinations(r.ids, 2)
                               for e in b.trace(b.evidence(full, r.query, pair, 3))]
                diag["alias_cases"] += int(alias_test(old, small, labels, labels_test))
    return dict(seeds=seeds, diagnostics=diagnostics, recent=sum(r.gold == 0 for r in data),
                reads=sum(len(x) for x in history.values()),
                runs={str(lim): {m: totals[lim, m] for m in modes} for lim in budgets})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    args = parser.parse_args()
    print(json.dumps(run(args.log), indent=2))
