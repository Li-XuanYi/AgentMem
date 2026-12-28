"""Project a shortage of addresses at the next cut onto the current merges."""
from itertools import product
from math import prod

from experiments.obligations.core import Oracle, indices
from experiments.obligations.pack import graph, clique, greedy


def options(rows, groups):
    return [sorted(set.intersection(*(set(rows[i]) for i in indices(g)))) for g in groups]


def advance(rows, groups, actions):
    """Discard omitted worlds. Atom indices are the current (group, reply)."""
    atoms, subset, back = {}, [], []
    for j, (g, a) in enumerate(zip(groups, actions, strict=True)):
        for i in indices(g):
            rest = {b: r for b, r in rows[i].items() if b != a}
            assert len(rest) == len(rows[i])-1
            key = (j, rows[i][a])
            atoms[key] = atoms.get(key, 0) | (1 << len(subset))
            subset.append(rest)
            back.append(i)
    return Oracle(subset), atoms, back


def certificates(rows, groups, k, cap=500):
    """A universal refutation, or None when even one tuple lacks a clique proof."""
    choices = options(rows, groups)
    if prod(map(len, choices)) > cap:
        return None
    certs = []
    for acts in product(*choices):
        oracle, mapping, _ = advance(rows, groups, acts)
        names, blocks = list(mapping), list(mapping.values())
        assert all(oracle.possible(g) for g in blocks)
        edges, order = graph(oracle, blocks, "adaptive")
        lower = clique(edges, order)
        if len(lower) <= k:
            return None
        certs.append([list(acts), [list(names[i]) for i in lower[:k+1]]])
    return certs


def inspect(rows, groups):
    """Minimize next width over all first action tuples with the partition fixed."""
    choices = options(rows, groups)
    lo, hi = len(rows), len(rows)
    details = []
    for acts in product(*choices):
        oracle, mapping, _ = advance(rows, groups, acts)
        blocks = list(mapping.values())
        edges, sequence = graph(oracle, blocks, "adaptive")
        lower = clique(edges, sequence)
        upper = greedy(oracle, blocks, "adaptive", sequence)
        lo = min(lo, len(lower))
        hi = min(hi, len(upper))
        details.append([list(acts), len(lower), len(upper)])
    return {"next_low": lo, "next_high": hi, "tuples": details}


def shrink(rows, groups, k):
    """Drop worlds when a clique proof still exists. No minimality claim."""
    current = list(groups)
    proof = certificates(rows, current, k)
    if not proof:
        return None
    for j, g in enumerate(groups):
        for i in indices(g):
            candidate = list(current)
            candidate[j] ^= 1 << i
            attempt = certificates(rows, [u for u in candidate if u], k, cap=96)
            if attempt:
                current, proof = candidate, attempt
    return dict(components=[list(indices(m)) for m in current if m], witnesses=proof)
