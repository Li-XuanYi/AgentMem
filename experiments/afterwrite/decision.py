"""Post-review control. Spend three simultaneous scores to choose one final value."""

import argparse
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from .learner import induce
from .merit import cases
from .planner import compile_test, reach, splits


def enroll(machine, n, bank):
    """The only data-dependent input to planning is a compact state per port."""
    return bytes(v for w in bank for v in machine.stream(n, w))


def read_tables(machine, n, saved):
    if len(saved) % n:
        raise ValueError("malformed checkpoint")
    return [reach(machine, tuple(saved[i:i+n])) for i in range(0, len(saved), n)]


def identify(tables, n):
    """Exhaustive nonadaptive search. A terminal word must be unique for each target."""
    best, result = None, None
    for masks in product(*tables):
        cost = sum(len(t[v]) for t, v in zip(tables, masks))
        if best is not None and cost >= best:
            continue
        decoder = {tuple((v >> i) & 1 for v in masks): i for i in range(n)}
        if len(decoder) == n:
            best = cost
            result = (tuple(t[v] for t, v in zip(tables, masks)), decoder)
    return result


def count_coverage(tables, n):
    full = (1 << n)-1
    return sum(any(q in t or (q ^ full) in t for t in tables) for q in splits(n))


def enumerate_banks(machine):
    n = 6
    edges = list(combinations(range(n), 2))
    tabs = {w: read_tables(machine, n, enroll(machine, n, [w]))[0] for w in edges}
    hist = Counter()
    for group in combinations(edges, 3):
        tables = [tabs[w] for w in group]
        plan = identify(tables, n)
        cost = None if plan is None else sum(map(len, plan[0]))
        hist[count_coverage(tables, n), cost] += 1
    return sorted([(q, cost, freq) for (q, cost), freq in hist.items()])


def frontier(machine):
    """Per-branch suffix caps. The second feedback may depend on the first."""
    n = 6
    groups = {"fresh": [()],
              "one_value": [(1, 1)],
              "overlap": [(0, 1), (1, 2), (2, 0)],
              "path": [(2, 0), (0, 3), (2, 4)],
              "disjoint": [(0, 1), (2, 3), (4, 5)],
              "three_values": [(0, 1, 2), (1, 2, 3), (2, 3, 4)],
              "all_values": [tuple(range(6))]*3}
    result = {}
    for name, bank in groups.items():
        tables = read_tables(machine, n, enroll(machine, n, bank))
        result[name] = {}
        for k in (1, 2, 3):
            curve = []
            for cap in range(6):
                limited = [{v: w for v, w in t.items() if len(w) <= cap} for t in tables]
                curve.append(sum(compile_test(limited, n, q, k) is not None for q in splits(n)))
            result[name][k] = curve
    return result


def run(root):
    init, costs, scored = Counter(), Counter(), Counter()
    machine = induce(next(cases(root, "d3", 0, 3, init)).reset_score)
    groups = {"overlap": ((0, 1), (1, 2), (2, 0)),
              "path": ((2, 0), (0, 3), (2, 4)),
              "disjoint": ((0, 1), (2, 3), (4, 5))}
    report = {}
    for name, ports in groups.items():
        saved = enroll(machine, 6, ports)
        tables = read_tables(machine, 6, saved)
        suffixes, decoder = identify(tables, 6)
        stats = Counter()
        for seed in (1, 2):
            for case in cases(root, "d3", seed, 6, costs):
                with case.branches(ports) as shadow:
                    bits = tuple(shadow.score(i, w) for i, w in enumerate(suffixes))
                # The final single action is taken in a separate clean sandbox.
                # Its result never feeds back into the classifier.
                case.counter = scored
                stats["final_correct"] += case.reset_score((decoder[bits],))
                stats["tasks"] += 1
                stats["extra_writes"] += sum(map(len, suffixes))
                stats["feedback_bits"] += len(bits)
        report[name] = dict(totals=stats, late_questions=count_coverage(tables, 6),
                            no_extra_queries=count_coverage([{k: w for k, w in t.items() if not w}
                                                            for t in tables], 6),
                            words=suffixes, saved_bytes=len(saved))
    return dict(compared=report, frontier=frontier(machine), learning=init, diagnostic=costs, final=scored,
                exhaustive=enumerate_banks(machine))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--merit", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().merit), sort_keys=True, indent=2))
