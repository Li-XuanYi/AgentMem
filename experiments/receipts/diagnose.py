"""Separate changes to write partitions, read addresses and action decoders."""

from collections import Counter
from itertools import combinations

if __package__:
    from .compiler import compile_program
else:
    from compiler import compile_program


def reads(rows, program):
    return sum(program.rules[program.encode[r.observed]].slot != -1 for r in rows)


def partition(program):
    # State numbers are arbitrary, so compare blocks by membership.
    return frozenset(frozenset(h for h, c in program.encode.items() if c == i)
                     for i in range(len(program.rules)))


def addresses(program):
    return {h: program.rules[c].slot for h, c in program.encode.items()}


def edge_bound(keys, flipped):
    """Minimum number of codes for independent binary orders, <=1 unknown.

    Each unknown pattern needs a dedicated query. Cover residual known
    vertices by adjacent pairs or singletons. Solve this tiny matching by
    enumeration, independently of the compiler.
    """
    edges = [k for k in keys if "U" in k]
    remaining = {k for k in keys if "U" not in k}
    for edge in edges:
        if edge not in flipped:
            remaining.difference_update(edge.replace("U", c) for c in "PD")
    pairs = [(a, b) for a, b in combinations(remaining, 2)
             if sum(x != y for x, y in zip(a, b)) == 1]
    for size in range(len(remaining) // 2, -1, -1):
        if any(len({v for pair in m for v in pair}) == 2 * size
               for m in combinations(pairs, size)):
            return len(edges) + len(remaining) - size


def analyze(rows, keys, swaps):
    uncertain = [h for h in keys if "U" in h]
    base = compile_program(rows, (0, 1))
    wide = compile_program(rows, (0, 1), cap=8, prefer_reads=True)
    frontier = {k: reads(rows, compile_program(rows, (0, 1), k, prefer_reads=True))
                for k in range(4, 9)}
    counts = Counter()
    results = {}
    for mask, modified in swaps(rows, return_rows=True):
        flipped = {k for bit, k in zip(mask, uncertain) if bit == "1"}
        small = compile_program(modified, (0, 1))
        broad = compile_program(modified, (0, 1), cap=8, prefer_reads=True)
        n = len(small.rules)
        if n != edge_bound(keys, flipped):
            raise ValueError("independent code counts disagree")
        counts[n] += 1
        result = {"codes": n,
                  "eight_blocks_changed": partition(broad) != partition(wide),
                  "eight_addresses_changed": addresses(broad) != addresses(wide)}
        if n == 4:
            # Match each code by its unique unknown-prefix anchor. Freeze all
            # query choices and reply-to-action maps from the unshuffled run.
            anchors = {small.encode[k]: base.encode[k] for k in uncertain}
            if len(anchors) != 4 or len(set(anchors.values())) != 4:
                raise ValueError("expected four independent anchors")
            correct = 0
            for row in rows:
                index = anchors[small.encode[row.observed]]
                rule = base.rules[index]
                action = rule.run((0, 1), row.replies.__getitem__)
                correct += row.rewards[action]
            result.update(four_blocks_changed=partition(small) != partition(base),
                          four_addresses_changed=addresses(small) != addresses(base),
                          frozen_correct_out_of_12=correct)
        results[mask] = result
    return {"reads_per_12": frontier, "code_histogram": dict(counts), "assignments": results}
