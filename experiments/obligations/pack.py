"""Color public histories. Relaxations are kept separate from deployable workers."""
from itertools import combinations

from .core import indices, obstruction


def graph(oracle, blocks, kind):
    edges = [0] * len(blocks)
    for i, j in combinations(range(len(blocks)), 2):
        if not oracle.possible(blocks[i] | blocks[j], kind):
            edges[i] |= 1 << j
            edges[j] |= 1 << i
    order = sorted(range(len(blocks)), key=lambda i: -edges[i].bit_count())
    return edges, order


def clique(edges, order):
    best = []
    for start in order:
        group, allowed = [start], edges[start]
        for i in order:
            if allowed >> i & 1:
                group.append(i)
                allowed &= edges[i]
        if len(group) > len(best):
            best = group
    return best


def greedy(oracle, blocks, kind, order):
    groups = []
    for i in order:
        if not oracle.possible(blocks[i], kind):
            return None
        for j, group in enumerate(groups):
            if oracle.possible(blocks[i] | group, kind):
                groups[j] |= blocks[i]
                break
        else:
            groups.append(blocks[i])
    return groups


def census(oracle, blocks, edges, check):
    """Count violations among *all* triangles in the compatibility graph."""
    total = bad = 0
    witness = None
    n = len(blocks)
    for i in range(n):
        for j in range(i + 1, n):
            if edges[i] >> j & 1:
                continue
            free = ((1 << n) - (1 << (j + 1))) & ~(edges[i] | edges[j])
            for k in indices(free):
                mask = blocks[i] | blocks[j] | blocks[k]
                total += 1
                if oracle.failure(mask):
                    bad += 1
                    if witness is None:
                        witness = (i, j, k)
                        assert not check(tuple(oracle.rows[t] for t in indices(mask)))
                        assert obstruction(oracle, [blocks[t] for t in witness]) == (0, 1, 2)
                        for x, y in combinations(witness, 2):
                            assert check(tuple(oracle.rows[t] for t in indices(blocks[x] | blocks[y])))
    return dict(compatible_triples=total, blocked_triples=bad, first=witness)


def limited(oracle, blocks, kind, k):
    """Greedily cover successful rows. Each history is bound to a single message.

    Process larger histories first. Among feasible extensions keep the most rows,
    favoring an occupied address. Discarded rows may still succeed at deployment.
    """
    groups, mapping = [], [-1] * len(blocks)
    for i in sorted(range(len(blocks)), key=lambda i: -blocks[i].bit_count()):
        best = (-1, 0, 0)
        for j in range(min(k, len(groups) + 1)):
            old = groups[j] if j < len(groups) else 0
            newer = old
            for t in indices(blocks[i]):
                if oracle.possible(newer | (1 << t), kind):
                    newer |= 1 << t
            best = max(best, ((newer ^ old).bit_count(), -j, newer))
        count, minus, rows = best
        if count:
            mapping[i] = -minus
            if -minus == len(groups):
                groups.append(rows)
            else:
                groups[-minus] = rows
    return groups, [max(0, j) for j in mapping]


def assignment(blocks, groups):
    return [next(j for j, g in enumerate(groups) if not b & ~g) for b in blocks]
