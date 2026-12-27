"""Learn tests from paired terminal bits. No world state or goal in this module."""

from collections import defaultdict
from random import Random
from typing import NamedTuple

from .stream import facts


class Probe(NamedTuple):
    task: int
    role: str
    forward: frozenset
    backward: frozenset
    y: int
    alt: int
    old_y: int
    old_alt: int


def fit(samples, mode, seed=0):
    rng = Random(seed)
    good, bad, directions = defaultdict(set), defaultdict(set), defaultdict(list)
    for p in samples:
        delta = p.alt - p.y
        if mode == "direct":
            delta = -1 if p.y else 1
        elif mode == "legacy":
            delta = p.old_alt - p.old_y
        directions[p.role].append(delta)
    if mode == "shuffle":
        for group in directions.values():
            rng.shuffle(group)
    for p in reversed(samples):
        delta = directions[p.role].pop()
        if not delta:
            continue
        win, lose = (p.forward, p.backward) if delta > 0 else (p.backward, p.forward)
        if mode == "ordinary":
            win, lose = (frozenset(a for a in x if "(" not in a) for x in (win, lose))
        oriented = mode in ("oriented", "oriented_no_skip")
        if not oriented or delta > 0:
            good[p.role].add((p.task, win))
        if not oriented or delta < 0:
            bad[p.role].add(lose)
    rules = {}
    for role, hits in sorted(good.items()):
        # Cover every harmful orientation by at least one missing predicate.
        # Greedy search, then remove redundant conjuncts. No optimality claim.
        miss = bad[role]
        candidates = set()
        support = defaultdict(set)
        for task, pos in hits:
            for attr in pos:
                support[attr].add(task)
        index = defaultdict(int)
        for bit, row in enumerate(miss):
            for a in row:
                index[a] |= 1 << bit
        for pos in {pos for _, pos in hits}:
            rem, clause = (1 << len(miss)) - 1, []
            while rem:
                options = [a for a in pos if len(support[a]) >= 2 and a not in clause]
                if not options:
                    break
                a = min(options, key=lambda a: ((rem & index[a]).bit_count(),
                                                -len(support[a]), len(a), a))
                reduced = rem & index[a]
                if reduced == rem:
                    break
                rem = reduced
                clause.append(a)
            if rem or not clause:
                continue
            for a in reversed(clause.copy()):
                smaller = set(clause) - {a}
                if not any(smaller <= x for x in miss):
                    clause.remove(a)
            if len({task for task, x in hits if set(clause) <= x}) >= 2:
                candidates.add(tuple(sorted(clause)))
        if candidates:
            rules[role] = sorted(candidates)
    return rules


def choose(slot, rules, source="basis", budget=1):
    clauses = rules.get(slot.role, ())
    if not clauses:
        return slot.original
    events = slot.evidence
    if source == "full":
        events = slot.full
    elif source == "recent":
        events = slot.full[len(slot.full) - len(events):]
    i = slot.original

    def wins(a, b):
        signals = facts(events, a, b, budget)
        return any(signals.issuperset(c) for c in clauses)

    matches = [j for j in range(len(slot.keys)) if j != i and wins(i, j) and not wins(j, i)]
    return matches[0] if len(matches) == 1 else i


def literal(slot, both):
    totals = [sum((e.mask >> i) & 1 for e in slot.full
                  if both or e.channel.startswith("user/")) for i in range(len(slot.keys))]
    return totals.index(max(totals)) if totals.count(max(totals)) == 1 else slot.original
