"""Post hoc all-evidence bounds for whole-session prefixes. See BUDGET_BOUND.md."""
from collections import Counter
from math import inf, isfinite
from operator import index

from .limits import limits


def budget_bound(scores, base, gold, sizes, cap, k=5):
    """Exact minimum cut edits and universal success. Sizes exclude separators."""
    k = index(k)
    cap = inf if cap == inf else index(cap)
    gold = frozenset(map(index, gold))
    weights = [index(size) + 1 for size in sizes]
    if k < 0 or cap < 0 or any(w < 1 for w in weights):
        raise ValueError("negative count, cap or size")
    if not gold or min(gold) < 0 or max(gold) >= len(scores):
        raise ValueError("expected nonempty evidence with valid indices")
    if len(base) != len(scores) or len(weights) != len(scores):
        raise ValueError("expected one base cut and size per session")

    low, current, high = [], [], []
    for i, (row, cut) in enumerate(zip(scores, base)):
        cut = index(cut)
        if not 0 <= cut < len(row) or not all(map(isfinite, row)):
            raise ValueError(f"invalid base cut or score row for session {i}")
        low.append((min(row), -i))
        current.append((row[cut], -i))
        high.append((max(row), -i))

    # Charge LF to every item, then refund the last one exactly once.
    evidence_bytes = sum(weights[i] for i in gold) - 1
    over_k, over_bytes = len(gold) > k, evidence_bytes > cap
    if over_k or over_bytes:
        reason = "both" if over_k and over_bytes else "count_only" if over_k else "bytes_only"
        return dict(min_edits=None, always=False, failure=reason)

    others = [i for i in range(len(scores)) if i not in gold]
    worst = min(low[i] for i in gold)
    blockers = [i for i in others if high[i] > worst]
    slack = k - len(gold)
    remaining = cap - evidence_bytes
    always = len(blockers) <= slack and sum(weights[i] for i in blockers) <= remaining

    best = min(high[i] for i in gold)
    thresholds = sorted(current[i] for i in gold if current[i] < best)
    thresholds.append(best)
    minimum = None
    for promotions, threshold in enumerate(thresholds):
        blockers = [i for i in others if current[i] > threshold]
        count = len(blockers)
        cost = sum(weights[i] for i in blockers)
        # Each demotion costs one edit. Removing the largest movable item
        # frees the most bytes while reducing the count by exactly one.
        movable = sorted(weights[i] for i in blockers if low[i] < threshold)
        edits = promotions
        while movable and (count > slack or cost > remaining):
            count -= 1
            cost -= movable.pop()
            edits += 1
        if count <= slack and cost <= remaining:
            minimum = edits if minimum is None else min(minimum, edits)
    return dict(min_edits=minimum, always=always,
                failure="ranking" if minimum is None else None)


def audit():
    from experiments.decision_memory.retrieval.benchmark import split
    from . import credit, index as fragment, read_caps
    from .data import HASH, ROOT, TARGET, read, target_inputs
    from .run import Cache, top5, verify

    for stage in ("fit", "build", "bounded", "predict"):
        verify(stage)
    read(ROOT / "summary.json", read_caps.SUMMARY_SHA)
    predictions = read(ROOT / "predictions.json", read_caps.PREDICTIONS_SHA)
    models = read(ROOT / "fit.json")["models"]
    cache = Cache()
    raw = read(TARGET, HASH[TARGET])
    _, rows, population = split(raw)
    if len(rows) != 334 or population["test"]["sessions"] != 15875:
        raise ValueError("unexpected test population")
    lookup = {item["question_id"]: item for item in raw}
    distribution = {name: Counter() for name in ("half", "w3")}
    caps = {str(cap) if cap != inf else "unlimited": cap for cap in read_caps.CAPS}
    stats = {key: dict(reachable=0, always=0, half=0, w3=0, half_rescuable=0,
                       half_need_multiple=0, impossible=dict(count_only=0, bytes_only=0,
                                                            both=0, ranking=0))
             for key in caps}
    for row in rows:
        docs = target_inputs(lookup[row.qid])
        features, arrays = fragment.alternatives(docs, [row.query], cache)
        scores = [a[0].tolist() for a in arrays]
        bases = dict(half=[max(1, (len(x) + 1) // 2) - 1 for x in features],
                     w3=[credit.select(models, x)["w3"] for x in features])
        sizes = [len(doc.encode("utf-8")) for doc in row.docs]
        gold = row.relevant()
        for name, base in bases.items():
            order = predictions[row.qid][name]
            if top5([s[j] for s, j in zip(scores, base)]) != order:
                raise ValueError(f"frozen top five differ for {name}")
            trace = read_caps.prefixes(row, order)
            for key, cap in caps.items():
                result = budget_bound(scores, base, gold, sizes, cap)
                edits = result["min_edits"]
                if (edits == 0) != trace.complete(cap):
                    raise ValueError(f"prefix mismatch for {name} at {key}")
                if cap == inf:
                    old = limits(scores, base, gold)
                    if edits != old["min_edits"] or result["always"] != old["always"]:
                        raise ValueError("unlimited bound differs from limits")
                    distribution[name]["impossible" if edits is None else str(edits)] += 1
                counts = stats[key]
                counts[name] += edits == 0
                if name == "half":
                    counts["always"] += result["always"]
                    if edits is None:
                        counts["impossible"][result["failure"]] += 1
                    else:
                        counts["reachable"] += 1
                        counts["half_rescuable"] += edits > 0
                        counts["half_need_multiple"] += edits >= 2

    original = read(ROOT / "limits.json")
    if (original["n"] != len(rows) or original["min_edits"] != distribution
            or original["all_choices_succeed"] != stats["unlimited"]["always"]):
        raise ValueError("unlimited totals differ from limits.json")
    prior = read(ROOT / "read_caps.json")
    for key, counts in stats.items():
        if prior["n"] != len(rows) or any(
                counts[m] != prior["caps"][key]["methods"][m]["correct"] for m in distribution):
            raise ValueError(f"coverage differs from read_caps.json at {key}")
    return dict(analysis="post hoc", n=len(rows), k=5, caps=stats)


if __name__ == "__main__":
    from .data import ROOT, save
    report = audit()
    save(ROOT / "budget_bound.json", report)
    print(report)
