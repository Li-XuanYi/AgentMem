"""Construct the indexing instance for the space lower bound."""

from itertools import product
from math import isqrt

from .summary import Rule


def pattern(depth):
    """Use disjoint parameter groups, setting higher bits before lower bits."""
    roles = []

    def assign(j):
        before = []
        for i in reversed(range(j)):
            before.extend(assign(i))
        letter = len(roles)
        roles.append(j)
        return [*before, letter, *reversed(before)]

    word = []
    for j in reversed(range(depth)):
        word.extend(assign(j))
    return word, roles


def shape(depth, n):
    groups = 2 ** (depth+1)
    return n*groups + 1, n**groups


def encode(depth, n, payload):
    """Adjacent row differences cause a suffix parity to be a chosen bit."""
    width, size = shape(depth, n)
    if len(payload) != size:
        raise ValueError("wrong payload length")
    side = isqrt(size)
    word, _ = pattern(depth)
    half = 1 << depth
    labels = list(product(range(n), repeat=half))

    def frame(index, offset, present):
        key = labels[index]
        start = [1 << ((offset+g)*n + key[g]) for g in word]
        core = (offset+half-1)*n + key[-1] if present else width-1
        return [*start, 1 << core, *reversed(start)]

    for i in range(side):
        yield from frame(i, 0, True)
        for j in range(side):
            bit = payload[i*side+j]
            if i+1 < side:
                bit ^= payload[(i+1)*side+j]
            yield from frame(j, half, bit)


def decoder(depth, n, index):
    width, size = shape(depth, n)
    if not 0 <= index < size:
        raise IndexError(index)
    _, roles = pattern(depth)
    half = 1 << depth
    digits = []
    for _ in range(2*half):
        digits.insert(0, index % n)
        index //= n

    def all_lower(group, j):
        return 1 << (((1 << j)-1)*width + group*n + digits[group])

    gates = [0]*depth
    for offset in (0, half):
        for g, j in enumerate(roles):
            gates[j] |= all_lower(offset+g, j)
    return gates, Rule(all_lower(half-1, depth), 0, all_lower(2*half-1, depth))
