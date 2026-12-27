"""Synthesize a small relation, its decoder and guarded updates from trial tables."""

from collections import defaultdict
from itertools import product


def fit(rewards, moves, *, fixed=None):
    """Exhaust all binary partitions modulo label reversal. No action semantics."""
    states = tuple(sorted(rewards))
    plans = range(len(rewards[states[0]]))
    if fixed is None:
        assignments = ({key: code for key, code in zip(states, (0,)+bits)}
                       for bits in product(range(2), repeat=len(states)-1))
    else:
        assignments = [fixed]
    best = None
    for code in assignments:
        bins = defaultdict(list)
        for state, z in code.items():
            for j, hint in enumerate(state):
                bins[z, j, hint].append(state)
        decoder, value = {}, 0
        for key, members in bins.items():
            scores = [sum(rewards[s][p] for s in members) for p in plans]
            decoder[key] = scores.index(max(scores))
            value += max(scores)
        if best is None or value > best[0]:
            best = value, code, decoder
    value, code, decoder = best
    # When a stale or incompatible reading contradicts the stored mark,
    # ignore it and take the highest-reward plan conditional on the mark.
    for z in set(code.values()):
        scores = [sum(rewards[s][p] for s in states if code[s] == z) for p in plans]
        decoder[z] = scores.index(max(scores))
    # A guard exists iff the new code is not determined by old code + event.
    # Probe a different object only if its response separates all target codes.
    trans = {}
    for op, transitions in moves.items():
        for z in sorted(set(code.values())):
            candidates = [(s, code[t]) for s, t in transitions.items() if code[s] == z]
            if not candidates:
                continue
            for j in (None, 1-op[0]):
                table = defaultdict(set)
                for s, target in candidates:
                    table[s[j] if j is not None else None].add(target)
                if all(len(values) == 1 for values in table.values()):
                    trans[z, op] = (j, {key: next(iter(v)) for key, v in table.items()})
                    break
            if (z, op) not in trans:
                trans[z, op] = (None, {})
    return value, code, decoder, trans


def step(trans, z, event, read):
    if z is None:
        return None
    j, table = trans[z, event]
    return table.get(None if j is None else read(j))
