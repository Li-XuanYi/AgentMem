"""Exact correlations for sampled time-independent stochastic phase programs.

Run from AgentMem with python -B -m experiments.switches.matrix_check.
Every sampled program is evaluated on the full uniform signed-permutation
distribution. Zero counts describe the samples only, not a polynomial identity.
"""

import json
from itertools import permutations, product
from math import factorial, prod
from random import Random


DENOMINATOR = 101
SEEDS = tuple(range(8))
SIZES = ((2, 2), (2, 3), (3, 2), (2, 4))


def _program(k, r, mode, length, seed):
    """Return one pair of integer transition matrices (+, -) per letter."""
    rng = Random(seed)
    entries = {"reset": 1, "handoff": 2}[mode]
    n = k * r

    def matrix():
        rows = []
        for state in range(n):
            start = state // k * k
            stop = min(n, start + k + entries)
            cuts = [0, *sorted(rng.sample(range(1, DENOMINATOR), stop - start - 1)),
                    DENOMINATOR]
            row = [0] * n
            row[start:stop] = [b - a for a, b in zip(cuts, cuts[1:])]
            rows.append(row)
        return rows

    return [(matrix(), matrix()) for _ in range(length)]


def _alternating_rows(program):
    """Signed terminal mass for the first T-1 letters and for all T letters.

    Summing over signs gives D_i = M_i^+ - M_i^-. For each subset S,
    append i last, multiplying the row for S - {i} by D_i and by -1
    for every larger letter in S. All arithmetic uses unbounded integers.
    """
    n = len(program[0][0])
    differences = [
        [[(j, a - b) for j, (a, b) in enumerate(zip(p, m)) if a != b]
         for p, m in zip(plus, minus)]
        for plus, minus in program
    ]
    rows = [[1] + [0] * (n - 1)]
    for mask in range(1, 1 << len(program)):
        out = [0] * n
        remaining = mask
        sign = 1
        while remaining:
            # Descending order makes the number of larger letters implicit.
            i = remaining.bit_length() - 1
            bit = 1 << i
            for mass, edges in zip(rows[mask ^ bit], differences[i]):
                if mass:
                    value = sign * mass
                    for j, weight in edges:
                        out[j] += value * weight
            remaining ^= bit
            sign = -sign
        rows.append(out)
    return rows[len(rows) // 2 - 1], rows[-1]


def _brute_force(program):
    """Enumerate signed words directly with the original dense matrices."""
    n = len(program[0][0])
    length = len(program)
    total = [0] * n
    for order in permutations(range(length)):
        inversions = sum(x > y for i, x in enumerate(order) for y in order[i + 1:])
        for signs in product((1, -1), repeat=length):
            target = (-1) ** inversions * prod(signs)
            row = [1] + [0] * (n - 1)
            for letter, sign in zip(order, signs):
                matrix = program[letter][int(sign < 0)]
                row = [sum(x * y for x, y in zip(row, col)) for col in zip(*matrix)]
            for j, mass in enumerate(row):
                total[j] += target * mass
    return total


def _normalizer(length):
    return factorial(length) * (2 * DENOMINATOR) ** length


def run():
    """Report maximal correlations over terminal +/-1 readouts, as fractions."""
    tiny = _program(2, 2, "handoff", 4, SEEDS[0])
    direct = _brute_force(tiny)
    if not any(direct) or _alternating_rows(tiny) != (_brute_force(tiny[:-1]), direct):
        raise AssertionError("signed permutation enumeration and subset DP disagree")

    cases = []
    for mode in ("reset", "handoff"):
        for k, r in SIZES:
            boundary = 2 * k * r - (r + 1 if mode == "reset" else 3)
            samples = [
                _alternating_rows(_program(k, r, mode, boundary + 1, seed))
                for seed in SEEDS
            ]
            for length, rows in enumerate(zip(*samples), start=boundary):
                # Choosing the sign of each component as readout maximizes E[target * output].
                numerators = [sum(map(abs, row)) for row in rows]
                cases.append({
                    "mode": mode, "k": k, "r": r, "T": length,
                    "nonzero": sum(x != 0 for x in numerators),
                    "trials": len(SEEDS),
                    "numerators_by_seed": numerators,
                    "denominator": _normalizer(length),
                })
    return {
        "row_denominator": DENOMINATOR,
        "seeds": list(SEEDS),
        "brute_force": {
            "mode": "handoff", "k": 2, "r": 2, "T": 4, "seed": SEEDS[0],
            "signed_words": factorial(4) * 2**4,
            "terminal_numerators": direct, "denominator": _normalizer(4),
            "matches_dp": True,
        },
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
