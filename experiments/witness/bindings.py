"""Retrospective two-option probes on public tool traces.

No field names, raw IDs or reference actions enter the learner. A schema
dictionary maps observed strings to opaque codes; equality lives within
one trajectory only. The extractor supplies the offered order IDs, query
and the independent simulator's target. This is conditional recovery,
not an end-to-end shopping agent.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from random import Random
import json

from .flow import Edge, compile_rule, marginal, receipt
from .retail import extract


def fields(obj, path=()):
    """Yield string values. Avoid treating dictionary object IDs as fields."""
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, list):
        for item in obj:
            yield from fields(item, path+("[]",))
    elif isinstance(obj, dict):
        for name, val in obj.items():
            key = "*" if any(c.isdigit() for c in name) else name
            yield from fields(val, path+(key,))


def arcs(history):
    """Domain-independent star expansion of returned JSON records."""
    out = set()
    for _, tool, payload in history:
        if not isinstance(payload, dict):
            continue
        terms = list(fields(payload))
        for (a,), u in [(p, x) for p, x in terms if len(p) == 1]:
            for route, v in terms:
                if u != v:
                    out.add(((tool, a, *route), u, v))
    return out


def inputs(row):
    # The *evaluation* supplies all available alternatives in recency order.
    # Only the offered pair is passed to each binary policy.
    ids = []
    for _, tool, obj in row["history"]:
        if tool == "get_order_details" and obj["order_id"] not in ids:
            ids.append(obj["order_id"])
        elif tool == "get_order_details":
            ids.remove(obj["order_id"])
            ids.append(obj["order_id"])
    return tuple(reversed(ids))


def graph_of(facts, schema, allowed=None):
    graph = defaultdict(list)
    edges = set()
    for key, u, v in facts:
        if key not in schema:
            continue
        index = schema[key]
        if allowed is not None and index not in allowed:
            continue
        edges.add((index, u, v))
        graph[u].append((index, v))
        graph[v].append((-index, u))
    return graph, len(edges)


def evidence(graph, query, options, depth):
    """First appearances by increasing path length, independent of the label."""
    reached = {q: {()} for q in query}
    seen = set(query)
    hits = []
    for _ in range(depth):
        frontier = defaultdict(set)
        for u, words in reached.items():
            for symbol, v in graph.get(u, ()):
                if v in seen:
                    continue
                for word in words:
                    frontier[v].add(word+(symbol,))
        sides = [frontier.get(v, set()) for v in options]
        hits.append(tuple(sorted((word, i) for i in (0, 1)
                                 for word in sides[i] - sides[1-i])))
        seen.update(frontier)
        reached = frontier
    return hits


def trace(hits):
    # A coarse, fixed prior monitor knows whether any evidence has arrived.
    # It never knows which side a previous event supported.
    found = False
    v = 0
    result = []
    for t, tokens in enumerate(hits):
        found |= bool(tokens)
        w = 1 if t+1 == len(hits) else 2+2*t+int(found)
        result.append(Edge(v, w, json.dumps(tokens, separators=(",", ":"))))
        v = w
    return tuple(result)


def flip(edge):
    opposite = sorted((p, 1-i) for p, i in json.loads(edge.event))
    return Edge(edge.u, edge.v, json.dumps(opposite, separators=(",", ":")))


def fit(bank, depth=3, exact=False):
    """Fit with symmetric augmentation of each observed receipt."""
    flows = marginal(bank)
    for item in bank:
        e = flip(item.edge)
        flows.setdefault(e, [0, 0])[1-item.vote] += item.weight
    # Publicly known topology, no prior votes for absent paths.
    support = set()
    for pattern in range(1 << depth):
        sample = [(((1,), 0),) if (pattern >> k) & 1 else () for k in range(depth)]
        support.update(trace(sample))
    return compile_rule(flows, support=support, exact=exact)


def selected(rule):
    return {abs(a) for edge in rule.writes for path, _ in json.loads(edge.event)
            for a in path if abs(a) != 1}


def rule_bytes(rule):
    body = [sorted(rule.inside), sorted((k.u, k.v, k.event, v)
                                       for k, v in rule.writes.items())]
    return len(json.dumps(body, separators=(",", ":")).encode())


def snapshot_bytes(facts, schema, allow):
    # Count a concrete wire format with uint16 local aliases and field
    # codes and a reverse string table. Includes the answers' opaque names.
    rows = [(schema[k], x, y) for k, x, y in facts if k in schema and schema[k] in allow]
    vocab = {z for _, x, y in rows for z in (x, y)}
    if len(vocab) >= 65536 or len(rows) >= 65536 or max(allow, default=0) > 65535:
        raise ValueError("wire format exceeded")
    return 4 + 6*len(rows) + sum(2 + len(x.encode()) for x in vocab)


@dataclass
class Example:
    group: int
    task: int
    facts: set
    query: tuple
    ids: tuple
    gold: int
    narrow: bool


def corpus(path):
    narrow = {(r["task"], r["trial"], r["position"]) for r in extract(path)}
    result = []
    for r in extract(path, broad=True):
        if r["strict"]:
            ids = inputs(r)
            result.append(Example(r["group"], r["task"], arcs(r["history"]),
                                  r["query"], ids, ids.index(r["gold"]),
                                  (r["task"], r["trial"], r["position"]) in narrow))
    return result


def pick(row, rng):
    # One simulated two-choice trial, a different independent coin for action.
    j = rng.choice([i for i in range(len(row.ids)) if i != row.gold])
    return tuple(sorted((j, row.gold)))


def predict(rule, graph, row, depth):
    scores = [0]*len(row.ids)
    for i, j in combinations(range(len(scores)), 2):
        hits = evidence(graph, row.query, (row.ids[i], row.ids[j]), depth)
        winner = (i, j)[rule.decide(trace(hits))]
        scores[winner] += 1
    return max(range(len(scores)), key=scores.__getitem__)


def closest_paths(g, row, depth):
    reads = [evidence(g, row.query, (v, None), depth) for v in row.ids]
    return min(range(len(reads)), key=lambda k: next(
        (i for i, hit in enumerate(reads[k]) if hit), depth))


def folds(data, depth):
    """Cache only evaluator-side quantities. Do not pass this cache to fit()."""
    for group in sorted({r.group for r in data}):
        train = [r for r in data if r.group != group]
        test = [r for r in data if r.group == group]
        assert not {r.task for r in train} & {r.task for r in test}
        schema = {k: i+2 for i, k in enumerate(sorted({k for r in train for k, _, _ in r.facts}))}
        paths, tests = [], []
        for r in train:
            table, _ = graph_of(r.facts, schema)
            choices = {}
            for other in range(len(r.ids)):
                if other == r.gold:
                    continue
                pair = tuple(sorted((other, r.gold)))
                choices[pair] = trace(evidence(table, r.query, [r.ids[k] for k in pair], depth))
            paths.append((r, choices))
        for r in test:
            full, _ = graph_of(r.facts, schema)
            raw = snapshot_bytes(r.facts, schema, set(schema.values()))
            tests.append((r, full, closest_paths(full, r, depth), raw))
        yield group, schema, paths, tests


def evaluate(prepared, seed=1, depth=3, mode="learn"):
    counts = defaultdict(int)
    for group, schema, train, test in prepared:
        rng = Random(seed*1000+group)
        bank = []
        for r, paths in train:
            options = pick(r, rng)
            a = rng.randrange(2)
            bank.append(receipt(paths[options], a, int(options[a] == r.gold), rng))
        if mode == "shuffle":
            votes = [r.vote for r in bank]
            rng.shuffle(votes)
            bank = [type(old)(old.edge, old.weight, vote) for old, vote in zip(bank, votes)]
        policy = fit(bank, depth, exact=(mode == "single"))
        keep = selected(policy)
        schema_bytes = len(json.dumps([k for k, v in schema.items() if v in keep],
                                      separators=(",", ":")).encode()) + 2*len(keep)
        for r, full, direct, raw in test:
            small, _ = graph_of(r.facts, schema, keep)
            y = predict(policy, small, r, depth)
            counts["n"] += 1
            counts["learned"] += int(y == r.gold)
            counts["all_fields_same_rule"] += int(predict(policy, full, r, depth) == r.gold)
            counts["selected_nearest"] += int(closest_paths(small, r, depth) == r.gold)
            counts["recent"] += int(r.gold == 0)
            counts["nearest_path"] += int(direct == r.gold)
            counts["fixed"] += int(r.gold != 0 and y == r.gold)
            counts["regressed"] += int(r.gold == 0 and y != r.gold)
            counts["narrow_n"] += int(r.narrow)
            counts["narrow_hit"] += int(r.narrow and y == r.gold)
            counts["program"] += rule_bytes(policy)+schema_bytes
            counts["snapshot"] += snapshot_bytes(r.facts, schema, keep)
            counts["full_snapshot"] += raw
    return dict(counts)


def run(path, seeds=10):
    data = corpus(path)
    prepared = list(folds(data, 3))
    result = {}
    for mode in ("learn", "single", "shuffle"):
        result[mode] = [evaluate(prepared, seed=i, mode=mode) for i in range(seeds)]
    return dict(users=len(prepared), tasks=len({r.task for r in data}), seeds=seeds, runs=result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    args = parser.parse_args()
    print(json.dumps(run(args.log), indent=2))
