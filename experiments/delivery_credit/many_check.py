"""Whole-table diagnostics for three alternatives, with aggregate output only.

h1 limits the hiding permission of this construction. Its errors say nothing
about the accuracy attainable by other h=1 algorithms (including enumeration).
"""
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from random import Random
from time import perf_counter_ns

from . import many
from .mask import bits
from .mask_check import B, K, ROOT, Meter, describe, indices
from .mask_data import cases

S = 3
C = K - B
CORE = (1 << C) - 1
OPTIONS = {"h2": {}, "h1": {"permission": 1}, "shift": {"shift": True},
           "drop_failed": {"drop_failed": True}}
METHODS = (*OPTIONS, "direct", "delete")


class MultiMeter(Meter):
    """Charge for the original prefix, even when a hidden item is absent."""
    def __init__(self, n, truth, permission):
        super().__init__(n, truth)
        self.permission = permission
        self.reader_ns = 0

    def query(self, s, cost):
        start = perf_counter_ns()
        answer = self.truth(s)
        self.reader_ns += perf_counter_ns() - start
        self.calls += 1
        self.reads += cost
        return answer

    def __call__(self, moved, cut, hidden):
        assert len(set(moved)) == len(moved) <= B
        assert len(set(hidden)) == len(hidden) <= self.permission
        assert all(C <= i < self.n for i in moved + hidden)
        assert C + len(moved) <= cut <= self.n
        order = list(moved) + [i for i in range(self.n) if i not in moved]
        return self.query(bits(order[:cut]) & ~bits(hidden), cut)


def deletion(n, meter):
    """Arbitrary subsets. Minimize on the core face, then block every minimum.

    A single reverse deletion pass reaches a minimum under monotonicity.
    Keep even over-budget minima for blocking. Charge the actual subset size.
    """
    full = (1 << n) - 1
    minima = []
    for _ in range(S):
        tried = set()
        for choice in product(*(indices(w) for w in minima)):
            subset = full ^ bits(set(choice))
            if subset in tried:
                continue
            tried.add(subset)
            if not meter.query(subset, subset.bit_count()):
                continue
            for i in range(n - 1, C - 1, -1):
                if subset >> i & 1:
                    smaller = subset ^ (1 << i)
                    if meter.query(smaller, smaller.bit_count()):
                        subset = smaller
            minima.append(subset & ~CORE)
            break
        else:
            break
    return tuple(minima)


def run_case(n, truth):
    # Share the deployment menu, never the labels. A short window has one cell.
    arms = ([CORE | bits(pair) for pair in combinations(range(C, n), B)]
            if n > K else [(1 << n) - 1])
    gold = {a for a in arms if truth(a)}
    results = {}
    for name in METHODS:
        options = OPTIONS.get(name, {})
        meter = MultiMeter(n, truth, options.get("permission", S - 1))
        start = perf_counter_ns()
        if name == "direct" or n <= K:
            pred = {a for a in arms if meter.query(a, min(n, K))}
            search_ns = perf_counter_ns() - start - meter.reader_ns
        else:
            terms = (deletion(n, meter) if name == "delete" else
                     many.recover(n, K, B, S, meter, **options))
            search_ns = perf_counter_ns() - start - meter.reader_ns
            pred = {a for a in arms if any(a & w == w for w in terms)}
        elapsed = perf_counter_ns() - start - meter.reader_ns
        results[name] = dict(exact=int(pred == gold), calls=meter.calls, reads=meter.reads,
                             fp=len(pred - gold), fn=len(gold - pred),
                             search_seconds=search_ns / 1e9, seconds=elapsed / 1e9)
    assert results["direct"]["exact"] and results["direct"]["calls"] == len(arms)
    if n > K:
        bound = sum(B**i for i in range(S)) + S * (1 + B * (n-C).bit_length())
        assert results["h2"]["calls"] <= bound
    return results, len(arms), 0 < len(gold) < len(arms)


def update(group, results, cells):
    group["n"] += 1
    group["cells"] += cells
    for name, row in results.items():
        stats = group.setdefault(name, Counter())
        stats.update(row)
        stats["max_calls"] = max(stats["max_calls"], row["calls"])


def public(rows):
    groups = defaultdict(Counter)
    for split, table in rows:
        n = (len(table) - 1).bit_length()
        assert len(table) == 1 << n
        results, cells, variable = run_case(n, table.__getitem__)
        family = "babi" if split in ("qa2", "qa3") else "catch"
        for key in (split, family, "all"):
            update(groups[key], results, cells)
            if n > K:
                update(groups[key + "/long"], results, cells)
                if variable:
                    update(groups[key + "/variable"], results, cells)
        if n > K:
            face, lengths = describe(table, CORE)
            update(groups["face/" + face], results, cells)
            if face != "nonmonotone" and len(lengths) <= S:
                assert results["h2"]["exact"] and results["delete"]["exact"]
                update(groups["in_model/long"], results, cells)
    assert [groups[k]["n"] for k in ("qa2", "qa3", "source_native", "fresh")] == [100, 100, 320, 320]
    return groups


def synthetic():
    n = 50
    assert (B, K, S) == (2, 5, 3)
    singles = ((3,), (4,))
    families = {
        "star": [singles + (pair,) for pair in combinations(range(5, n), B)] + [singles, ()],
        "overflow": [((3, 4, 5), (6, 7, 8), (9, j)) for j in range(10, n)],
        "overlap": [((3, 4), (3, 5), (4, j)) for j in range(6, n)],
    }
    out = defaultdict(Counter)
    for family, rows in families.items():
        for i, chains in enumerate(rows):
            order = list(range(n))
            shuffled = order[:C] + Random(17 + i).sample(order[C:], n - C)
            for key, positions in ((family, order), (family + "/permuted", shuffled)):
                terms = tuple(bits(positions[x] for x in chain) for chain in chains)

                def success(subset):
                    return any(subset & w == w for w in terms)

                results, cells, _ = run_case(n, success)
                assert results["h2"]["exact"] and results["delete"]["exact"]
                update(out[key], results, cells)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    report = dict(b=B, k=K, s=S, groups=public(cases()), synthetic=synthetic(),
                  h1="Permission ablation of this construction only",
                  timing="Totals excluding reader, menu setup and grading. "
                         "seconds includes table expansion, search_seconds excludes it.")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "many.json").write_text(json.dumps(report, sort_keys=True), encoding="utf8")
    for name in ("all", "all/long", "in_model/long", "face/nonmonotone", *report["synthetic"]):
        group = report["groups"].get(name) or report["synthetic"][name]
        print(name, group["n"], {m: group[m]["exact"] for m in METHODS})
