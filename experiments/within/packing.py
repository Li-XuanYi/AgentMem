"""Exact one-task feedback capacity for the small cases in PACKING.md."""

from functools import reduce
from itertools import combinations
import json
from operator import xor
from pathlib import Path

from .design import bits, complete, increment, independent, primitives, signature


CASES = ((2, 2), (2, 3), (3, 2), (2, 4))


def _reachable(k, d):
    """Close raw subsequence signatures under all letters, without atoms."""
    start = (1,) + (0,) * d
    seen, pending = {start}, [start]
    while pending:
        row = pending.pop()
        for e in range(k):
            child = (1,) + tuple(row[j+1] ^ (row[j] << (e * k**j)) for j in range(d))
            if child not in seen:
                seen.add(child)
                pending.append(child)
    return seen


def _pack(k, row):
    value = 0
    for j in reversed(range(len(row))):
        value = (value << (k**j)) | row[j]
    return value


def _rank(rows):
    pivots = {}
    for row in rows:
        independent(pivots, row)
    return len(pivots)


def _raw_minima(k, d, states):
    """Enumerate spans of the raw nuisance rows, independently of the cube."""
    low_bits = sum(k**j for j in range(d))
    if low_bits > 7:
        return None
    low_mask = (1 << low_bits) - 1
    rows = [_pack(k, row) for row in states]
    spaces = {frozenset({0})}
    for v in sorted({x & low_mask for x in rows}):
        spaces.update([space.union(x ^ v for x in space)
                       for space in spaces if v not in space])

    costs = [len(rows)+1] * (k**d+1)
    for space in spaces:
        low_rank = len(space).bit_length()-1
        full_rank = _rank(x for x in rows if (x & low_mask) in space)
        # Lift a basis of the low rows first, then extend by independent rows.
        for gain in range(full_rank-low_rank+1):
            costs[gain] = min(costs[gain], low_rank+gain)
    return dict(spaces=len(spaces), min_reads=costs)


def _word(atoms, mask):
    return tuple(e for i in bits(mask) for e in atoms[i].path)


def _check_coordinates(k, d, states, atoms, weights):
    cube = [signature(k, d, _word(atoms, mask)) for mask in range(len(weights))]
    assert len(cube) == len(states) and set(cube) == states
    # Boolean Möbius inversion. Each coefficient packs all subsequence columns.
    coeff = [_pack(k, row) for row in cube]
    for i in range(len(atoms)):
        for mask in range(len(cube)):
            if mask & (1 << i):
                coeff[mask] ^= coeff[mask ^ (1 << i)]
    ranks = []
    for j in range(d+1):
        through_j = (1 << sum(k**r for r in range(j+1))) - 1
        assert all(not (c & through_j) for c, w in zip(coeff, weights) if w > j)
        leading = [c & through_j for c, w in zip(coeff, weights) if w == j]
        ranks.append(_rank(leading))
        assert ranks[-1] == len(leading) == k**j
    return ranks


def _subsets(mask):
    sub = mask
    while sub:
        yield sub
        sub = (sub-1) & mask
    yield 0


def minimum_families(top):
    """For each target rank, keep a smallest union of principal downsets."""
    ideals = [frozenset(_subsets(mask)) for mask in top]
    for r in range(len(top)+1):
        yield min((frozenset().union(*part) for part in combinations(ideals, r)), key=len)


def timeline(atoms, d, family):
    """Emit (point, forward events before this read) on one uninterrupted stream."""
    previous = ()
    for mask in sorted(family):
        word = _word(atoms, mask)
        yield mask, complete(previous, 1, d) + word
        previous = word


def _verify_witness(k, d, atoms, family, targets):
    levels, rows, events = [1] + [0]*d, {}, 0
    for mask, fragment in timeline(atoms, d, family):
        for e in fragment:
            increment(levels, k, e)
        events += len(fragment)
        assert tuple(levels) == signature(k, d, _word(atoms, mask))
        rows[mask] = _pack(k, levels)
    directions = [reduce(xor, (rows[s] for s in _subsets(t))) for t in targets]
    low_mask = (1 << sum(k**j for j in range(d))) - 1
    assert all(not (x & low_mask) for x in directions)
    assert _rank(directions) == len(targets)
    return events


def audit(k, d):
    if (k, d) not in CASES:
        raise ValueError("exhaustive audit limited to CASES")
    atoms = primitives(k, d)
    weights = [sum(atoms[i].degree for i in bits(mask)) for mask in range(1 << len(atoms))]
    states = _reachable(k, d)
    ranks = _check_coordinates(k, d, states, atoms, weights)
    top = [m for m, w in enumerate(weights) if w == d]
    costs, events, witnesses = [], [], []
    for r, family in enumerate(minimum_families(top)):
        targets = [m for m in top if m in family]
        assert len(targets) == r
        costs.append(len(family))
        events.append(_verify_witness(k, d, atoms, family, targets))
        witnesses.append(targets)
    raw = _raw_minima(k, d, states)
    if raw is not None:
        assert raw["min_reads"] == costs
    return dict(k=k, d=d, atom_degrees=[a.degree for a in atoms],
                reachable=len(states), layer_ranks=ranks, raw_check=raw,
                single_task_min_reads=costs,
                pooled_min_cap=[0] + sorted(1 << m.bit_count() for m in top),
                witness_top_masks=witnesses, witness_events=events)


def run():
    return [audit(k, d) for k, d in CASES]


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(run(), indent=2) + "\n", encoding="utf-8", newline="\n")
