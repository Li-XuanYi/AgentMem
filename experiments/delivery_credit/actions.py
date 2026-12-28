"""Offline action tables for two promotions. Predictions require no feedback."""
from collections import Counter
from functools import lru_cache
from itertools import permutations

import numpy as np
from .receipt import observe, _recover, _group

CAPS = np.array([1024, 2048, 4096, 8192, np.inf])
METHODS = ("d2", "d2_single", "d2_direct", "d2_one_budget", "d2_additive")


@lru_cache(maxsize=16)
def layout(n):
    """Index n is an empty slot, zero is a real candidate position."""
    if not 1 <= n <= 50:
        raise ValueError("invalid pool size")
    moves = [()] + [(i,) for i in range(n)] + list(permutations(range(n), 2))
    slots = np.array([m + (n,)*(2-len(m)) for m in moves], np.int32)
    order = np.array([m + tuple(j for j in range(n) if j not in m) for m in moves], np.int32)
    return slots, order, order.argsort(axis=1)


def responses(n, markers, costs):
    """Rows are actions. Rank n+1 denotes failure, even at unbounded bytes."""
    _, order, positions = layout(n)
    if not markers or -1 in markers:
        return np.full(len(order), n+1), np.zeros((len(order), len(CAPS)), bool)
    rank = positions[:, markers].max(axis=1)+1
    prefix = np.cumsum(np.asarray(costs)[order[:, :5]], axis=1)-1
    amount = prefix[np.arange(len(order)), np.minimum(rank, 5)-1]
    return rank, (rank[:, None] <= 5) & (amount[:, None] <= CAPS)


def features(x, groups, similarities):
    n = len(x)
    slots, _, _ = layout(n)
    a, b = slots.T
    flags = (np.arange(n) < 5).astype(float)
    items = np.column_stack((x, flags, flags[:, None]*x, np.ones(n)))
    items = np.vstack([items, np.zeros(items.shape[1])])
    pairs = b < n
    shared = np.zeros((len(b), 2))
    left, right = a[pairs], b[pairs]
    shared[pairs, 0] = groups[left] == groups[right]
    shared[pairs, 1] = similarities[left, right]
    both = np.where(pairs)[0]
    interactions = np.zeros((len(a), 2*x.shape[1]))
    interactions[both] = np.column_stack((x[left]*x[right], np.abs(x[left]-x[right])))
    return np.column_stack((items[a], items[b], shared, interactions)), items[a]+items[b]


def probe(gold, costs, calls, rng):
    """One reachability bit (already counted), then uniformly sampled direct queries."""
    n = len(costs)
    order = layout(n)[1]
    picks = rng.integers(0, len(order), size=calls-1)
    limits = rng.choice(CAPS, size=calls-1)
    targets, seen, byte_count = [], n, int(sum(costs))-1
    for i, cap in zip(picks, limits, strict=True):
        prefix = order[i, :5]
        delivered = prefix[np.cumsum(costs[prefix])-1 <= cap]
        seen += len(delivered)
        byte_count += max(0, int(costs[delivered].sum())-1)
        targets.append(set(gold).issubset(delivered.tolist()))
    return picks, np.array(targets, float), seen, byte_count


def _accumulate(sums, name, x, y):
    if not len(x):
        return
    if name not in sums:
        sums[name] = [np.zeros((x.shape[1], x.shape[1])), np.zeros(x.shape[1]), 0]
    part = sums[name]
    part[0] += x.T@x / len(x)
    part[1] += x.T@y / len(x)
    part[2] += 1


def opportunity(rank, all_hits, n):
    """Quantify unreachable and two-promotion-only repairs. Not a model input."""
    c = Counter(questions=1, reachable=int(rank[0] <= n), actions=len(rank))
    for tag, j in (("top5", -1), ("bytes4096", 2)):
        y = all_hits[:, j]
        c[tag+"_base"] = int(y[0])
        c[tag+"_single"] = int(y[:1+n].any())
        c[tag+"_double"] = int(y.any())
        c[tag+"_both_needed"] = int(y.any() and not y[:1+n].any())
        c[tag+"_unavoidable"] = int(y.all())
    return c


def audit_bytes(gold, costs, stats):
    """Audit-only replay. None of the measurements is a deployment feature."""
    n = len(costs)
    gold = set(gold)
    out = Counter()
    def judge(prefix):
        out["calls"] += 1
        out["positions"] += len(prefix)
        out["bytes"] += max(0, sum(int(costs[i]) for i in prefix)-1)
        return gold.issubset(prefix)
    _recover(n, 2, judge)
    if (out["calls"], out["positions"]) != (stats["calls"], stats["positions"]):
        raise AssertionError("receipt audit mismatch")
    total = out["bytes"]
    out.clear()
    _group(n, 2, judge, stats["calls"])
    if (out["calls"], out["positions"]) != (stats["group_calls"], stats["group_positions"]):
        raise AssertionError("group testing audit mismatch")
    return {"receipt_bytes":total, "group_bytes":out["bytes"]}


def fit(stream):
    rng = np.random.default_rng(17)
    totals, by_size, opportunities, sums, hist = Counter(), {}, Counter(), {}, Counter()
    for (x, groups, similarities, costs), gold in stream:
        n = len(x)
        markers, stats = observe(n, gold)
        totals.update(stats)
        totals.update(audit_bytes(gold, costs, stats))
        hist[stats["calls"]] += 1
        bucket = ("miss" if not markers else "small" if len(gold) <= 3 else "large")
        by_size.setdefault(bucket, Counter()).update(stats)
        by_size[bucket]["n"] += 1
        rank, table = responses(n, markers, costs)
        # Full supervision is used as an audit and by the separate direct-probe baseline.
        full, teacher = responses(n, gold, costs)
        if not np.array_equal(rank, full) or not np.array_equal(table, teacher):
            raise AssertionError("the replay table differs from the supervised teacher")
        opportunities.update(opportunity(rank, table, n))
        totals["direct_calls"] += stats["calls"]
        if not markers:
            totals["direct_positions"] += n
            totals["direct_bytes"] += int(sum(costs))-1
            continue
        design, additive = features(x, groups, similarities)
        target = table.mean(axis=1)
        delta = target-target[0]
        single_cap = table[:, -1].astype(float)
        picks, rewards, seen, seen_bytes = probe(gold, costs, stats["calls"], rng)
        totals["direct_positions"] += seen
        totals["direct_bytes"] += seen_bytes
        _accumulate(sums, "d2", design[1:], delta[1:])
        _accumulate(sums, "d2_one_budget", design[1:], (single_cap-single_cap[0])[1:])
        _accumulate(sums, "d2_additive", additive[1:], delta[1:])
        _accumulate(sums, "d2_single", additive[1:n+1], delta[1:n+1])
        _accumulate(sums, "d2_direct", np.column_stack([design[picks], np.ones(len(picks))]), rewards)
    models = {m:np.linalg.solve(a/n+.001*np.eye(len(b)), b/n).tolist()
              for m,(a,b,n) in sums.items()}
    if set(models) != set(METHODS):
        raise ValueError("not enough training observations")
    return models, dict(totals=dict(totals), by_size={k:dict(v) for k,v in by_size.items()},
                        calls_histogram=dict(hist), opportunity=dict(opportunities),
                        fit_n={m:r[2] for m,r in sums.items()})


def predict(models, x, groups, similarities):
    full, additive = features(x, groups, similarities)
    top = {}
    for m, w in models.items():
        if m == "d2_direct":
            # Subtracting the predicted no-op cancels the intercept.
            estimate = full @ w[:-1]
        elif m in ("d2_single", "d2_additive"):
            estimate = additive @ w
        else:
            estimate = full @ w
        if not np.isfinite(estimate).all() or estimate[0] != 0:
            raise ValueError("invalid deployment estimates")
        top[m] = layout(len(x))[1][int(estimate.argmax()), :5]
    return top
