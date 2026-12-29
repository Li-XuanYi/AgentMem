"""Diagnose ambiguity under one damaged event, with exhaustive small-prefix checks."""
from collections import Counter
from itertools import chain, product
from statistics import median
import random

from .ports import ANCHOR, decode, deletion_oracle, limits, permitted, signature, solutions
from .paths import paths


def corrupt(path, j):
    """Swap endpoints inside a single event at the join of contacts j and j+1."""
    a, b, left = path[j]
    c, d, right = path[j+1]
    if b == ANCHOR or c != b+1:
        raise ValueError("not an internal transfer")
    return path[:j]+[(a, b, tuple(sorted((s, 1-t) for s, t in left))),
                     (c, d, tuple(sorted((1-s, t) for s, t in right)))]+path[j+2:]


def valid(widths, records):
    code = signature(widths, records)
    classes = {k: decode(widths, code, k) for k in ("strict", "edge", "event")}
    if classes["event"] != deletion_oracle(widths, records):
        raise AssertionError("event oracle mismatch")
    return classes


def majority(edges, n):
    votes = [Counter() for _ in range(n)]
    for a, b, pairs in edges:
        if len(pairs) == 1:
            for t, i in zip((a, b), pairs[0]):
                if t != ANCHOR:
                    votes[t][i] += 1
    return [{k for k in (0, 1) if v[k] == max(v[0], v[1])} for v in votes]


def stress(records, n, target):
    """Try every observable two-sided transfer. Compute sparse changes in failed edges."""
    widths = (2,)*n
    programs = list(product(range(2), repeat=n))
    edges = list(chain.from_iterable(records))
    hist = Counter(edges)
    by_program = {w: sum(c for e, c in hist.items() if not permitted(e, w)) for w in programs}
    assert {w for w, c in by_program.items() if not c} == {target}
    first, total = None, Counter()
    for i, path in enumerate(records):
        for j in range(len(path)-1):
            new = corrupt(path, j)
            before, after = path[j:j+2], new[j:j+2]
            if first is None:
                broken = records[:i]+[new]+records[i+1:]
                classes = valid(widths, broken)
                first = dict(path=i, contact=j, programs={k: len(v) for k, v in classes.items()},
                             contains={k: target in v for k, v in classes.items()})
            # No program with more than four original failures can be reduced to two.
            costs = {w: c+sum(permitted(a, w)-permitted(b, w) for a, b in zip(before, after))
                     for w, c in by_program.items() if c <= 4}
            if costs != {target: 2}:
                # The compact proof below requires isolated ground truth on this corpus.
                raise ValueError("unexpected competing program, use exact per-case solver")
            total.update(perturbations=1, edge_infeasible=1, event_identified=1)
    runner_up = min(c for w, c in by_program.items() if w != target)
    votes = majority(edges, n)
    assert votes == [{t} for t in target]
    margins = []
    for k, bit in enumerate(target):
        v = Counter(a[0][i] for u, v, a in edges if len(a) == 1
                    for i, port in enumerate((u, v)) if port == k)
        margins.append(v[bit]-v[1-bit])
    if min(margins) <= 4:
        raise ValueError("majority guarantee does not apply")
    return dict(first=first, total=total, min_wrong_cost=runner_up, majority_margins=margins,
                clean={k: len(v) for k, v in valid(widths, records).items()})


def early(episodes, n, target):
    """Earliest identifiable episode for 100 fixed shuffles of source stories."""
    widths = (2,)*n
    programs = list(product(range(2), repeat=n))
    all_paths = [list(paths([ep])) for ep in episodes]
    immediate = [list(paths([ep], adjacent=True)) for ep in episodes]
    firsts, prefix = [], Counter()
    for seed in range(100):
        order = list(range(len(episodes)))
        random.Random(5600+seed).shuffle(order)
        chosen, hits, strict = {}, set(), set()
        for time, i in enumerate(order, 1):
            hits.update(chain.from_iterable(all_paths[i]))
            strict.update(chain.from_iterable(immediate[i]))
            groups = dict(full=hits, local={e for e in hits if len(e[2]) == 1},
                          anchored={e for e in hits if ANCHOR in e[:2]}, adjacent=strict)
            for key, pool in groups.items():
                if key not in chosen and solutions(widths, pool) == {target}:
                    chosen[key] = time
            if len(chosen) == len(groups):
                break
        firsts.append(chosen)
        # Each early sample contains the first 8 stories, in their original within-story order.
        small = [p for i in order[:8] for p in all_paths[i]]
        if not any(len(p) > 1 for p in small):
            continue
        j = next(k for k, p in enumerate(small) if len(p) > 1)
        small[j] = corrupt(small[j], 0)
        result = valid(widths, small)
        assert target in result["event"]
        minimum = min(sum(not permitted(e, w) for p in small for e in p) for w in programs)
        best = {w for w in programs if sum(not permitted(e, w) for p in small for e in p) == minimum}
        mv = majority(chain.from_iterable(small), n)
        prefix.update(samples=1, event_unique=int(result["event"] == {target}),
                      edge_empty=int(not result["edge"]), edge_excludes=int(target not in result["edge"]),
                      majority_unique=int(mv == [{k} for k in target]),
                      majority_excludes=int(any(k not in v for k, v in zip(target, mv))),
                      consensus_unique=int(best == {target}), consensus_excludes=int(target not in best))
    return dict(median={k: median(d[k] for d in firsts) for k in firsts[0]},
                earlier={k: sum(d["full"] < d[k] for d in firsts) for k in firsts[0]},
                firsts=firsts, perturbed_prefixes=prefix)


def run(episodes, report):
    limits()
    rule = tuple(report["0"]["rule"])
    records = list(paths(episodes))
    return dict(early=early(episodes, len(rule), rule),
                robustness=stress(records, len(rule), rule))
