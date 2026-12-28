"""Post hoc byte caps for the frozen top five. See READ_CAPS.md."""
from bisect import bisect_right
from dataclasses import dataclass
from math import inf, isfinite
from statistics import median

from experiments.decision_memory.retrieval import benchmark
from . import score
from .data import HASH, ROOT, TARGET, read, save

PREDICTIONS_SHA = "f5b509799aa837b7a9fd95e45095ca0eac8f2ecb7ba1521581116fa945e1ae7f"
SUMMARY_SHA = "7a49110f9007ba658d1fdd2e6626f3a978f200a5ace80b008a76640b4c8c2b8f"
CAPS = (4096, 8192, 16384, inf)
WRITERS = ("w1", "w3")


@dataclass(frozen=True)
class Prefixes:
    # Cumulative cost, including the empty prefix at position zero.
    costs: tuple[int, ...]
    required: int | float

    def returned(self, cap):
        count = bisect_right(self.costs, cap) - 1
        return count, self.costs[count]

    def complete(self, cap):
        return isfinite(self.required) and self.required <= cap


def prefixes(row, order):
    """Measure every whole-session prefix. Evidence never controls delivery."""
    costs = [0]
    missing = row.evidence.copy()
    required = inf
    for rank, pos in enumerate(order):
        costs.append(costs[-1] + int(rank > 0) + len(row.docs[pos].encode("utf-8")))
        missing.discard(row.ids[pos])
        if not missing and required == inf:
            required = costs[-1]
    return Prefixes(tuple(costs), required)


def totals(items, cap):
    n = len(items)
    correct = sum(p.complete(cap) for p in items)
    counts, sizes = zip(*(p.returned(cap) for p in items))
    return dict(n=n, correct=correct, all=correct/n, mean_bytes=sum(sizes)/n,
                mean_sessions=sum(counts)/n, total_sessions=sum(counts))


def paired(items, baseline, cap):
    gain = loss = unlimited_net = 0
    for a, b in zip(items, baseline, strict=True):
        gain += a.complete(cap) and not b.complete(cap)
        loss += b.complete(cap) and not a.complete(cap)
        unlimited_net += a.complete(inf) - b.complete(inf)
    net = gain - loss
    return dict(n=len(items), gain=gain, loss=loss, net=net, delta=net/len(items),
                change_vs_unlimited=net-unlimited_net)


def thresholds(items):
    finite = [p.required for p in items if isfinite(p.required)]
    return dict(finite=len(finite), infinite=len(items)-len(finite),
                median_finite_bytes=median(finite) if finite else None)


def shared_hits(items, baseline):
    both = [(a.required, b.required) for a, b in zip(items, baseline, strict=True)
            if a.complete(inf) and b.complete(inf)]
    return dict(n=len(both), fewer=sum(a < b for a, b in both),
                equal=sum(a == b for a, b in both), more=sum(a > b for a, b in both))


def verify(unlimited, rows, predictions, summary):
    """Cross-check the full original test table and the two primary contrasts."""
    from experiments.decision_memory.retrieval.run import summarize

    scores = {r.qid: {m: benchmark.metrics(order, r)
                      for m, order in predictions[r.qid].items()} for r in rows}
    if summarize(rows, scores) != summary["test"]:
        raise ValueError("Original test metrics changed")
    for method, stats in unlimited["methods"].items():
        if any(stats[key] != summary["test"][method][key] for key in ("n", "correct", "all")):
            raise ValueError("Unlimited coverage changed")
    for method, stats in unlimited["vs_minilm"].items():
        if any(stats[key] != summary["primary"][method][key] for key in ("n", "gain", "loss", "delta")):
            raise ValueError("Unlimited paired comparison changed")


def audit(predictions, raw, summary):
    methods = score._validate(predictions, raw)
    _, rows, split = benchmark.split(raw)
    if len(rows) != 334 or split["test"]["sessions"] != 15875:
        raise ValueError("Unexpected test population")
    traces = {m: [prefixes(r, predictions[r.qid][m]) for r in rows] for m in methods}
    base = traces["minilm"]
    caps = {}
    for cap in CAPS:
        caps[str(cap) if isfinite(cap) else "unlimited"] = {
            "methods": {m: totals(items, cap) for m, items in traces.items()},
            "vs_minilm": {m: paired(traces[m], base, cap) for m in WRITERS},
        }
    verify(caps["unlimited"], rows, predictions, summary)
    return dict(analysis="post hoc", n=len(rows), caps=caps,
                required_bytes={m: thresholds(items) for m, items in traces.items()},
                shared_hits_vs_minilm={m: shared_hits(traces[m], base) for m in WRITERS})


def main():
    report = audit(read(ROOT/"predictions.json", PREDICTIONS_SHA), read(TARGET, HASH[TARGET]),
                   read(ROOT/"summary.json", SUMMARY_SHA))
    save(ROOT/"read_caps.json", report)
    for cap, table in report["caps"].items():
        print(cap, table["vs_minilm"])


if __name__ == "__main__":
    main()
