"""Exact uniform correlations on a/b followed by a permutation of 0,...,n-1.

Run with python -B -m experiments.switches.check_span.  A cut after j input
symbols is recorded as j, counting the initial a/b.  The target is the parity
sign of the permutation for a and its negative for b.

For two states, subtract the output on b from that on a, then divide by two.
The initial pair and terminal readout contribute an overall factor in {0,+1,-1}.
We may set a -> 0, b -> 1 and read out (+1,-1), taking the absolute value
and reversing the readout if needed. Each suffix transition T multiplies the
state difference by T(1)-T(0). The four maps thus give 0,0,+1,-1. Since each
symbol occurs once, the score is affine in each slope separately. A zero can
always be replaced by one of the two endpoints without decreasing the score.
Enumerating sign tables therefore gives the exact maximum over all maps.

Two suffix positions in the same phase cancel in pairs under transposition.
At p=n the only surviving cuts give lengths (2,1,...,1), where the signed
sum is the determinant of the slope matrix. Setting every entry to +1
except diagonal entries 2 through n, set to -1, gives determinant (-2)^(n-1)
by subtracting row one from the others. Choose the readout sign accordingly.
Extra phases can copy a table.
"""

import json
from fractions import Fraction
from itertools import combinations, permutations, product
from math import prod


def _suffixes(n):
    for word in permutations(range(n)):
        inversions = sum(x > y for i, x in enumerate(word) for y in word[i + 1:])
        yield word, (-1) ** inversions


def _replay(suffixes, cuts, tables, readout):
    """Independently execute both full words, starting from state zero."""
    total = 0
    for suffix, parity in suffixes:
        for first, sign in (("a", 1), ("b", -1)):
            state = phase = 0
            for pos, symbol in enumerate((first,) + suffix):
                if pos in cuts:
                    phase += 1
                state = tables[phase][str(symbol)][state]
            total += parity * sign * readout[state]
    return Fraction(total, 2 * len(suffixes))


def _result(n, suffixes, cuts, tables, readout, optimum):
    if _replay(suffixes, cuts, tables, readout) != optimum:
        raise AssertionError("full-word replay disagrees with the search")
    return dict(k=len(readout), n=n, p=len(tables), words=2 * len(suffixes),
                max_correlation=float(optimum), exact=str(optimum),
                witness=dict(cuts=cuts, tables=tables, readout=readout))


def _binary(n, p, suffixes):
    best = -1
    cut_scores = []
    for cuts in combinations(range(1, n + 1), p - 1):
        phases = [sum(c <= i for c in cuts) for i in range(1, n + 1)]
        # Collect identical monomials before enumeration. Rows with only the
        # first symbol have no suffix variables. A zero polynomial needs one
        # representative table for replay.
        coefficients = {}
        for word, parity in suffixes:
            key = tuple(sorted(t * n + x for t, x in zip(phases, word)))
            coefficients[key] = coefficients.get(key, 0) + parity
        terms = [(key, v) for key, v in coefficients.items() if v]
        candidates = product((1, -1), repeat=n * p) if terms else [(1,) * (n * p)]
        local = -1
        for slopes in candidates:
            value = sum(v * prod(slopes[i] for i in key) for key, v in terms)
            local = max(local, abs(value))
            if abs(value) > best:
                best, witness_cuts, witness_slopes = abs(value), cuts, slopes
                readout = (1, -1) if value >= 0 else (-1, 1)
        cut_scores.append(dict(cuts=cuts, exact=str(Fraction(local, len(suffixes)))))

    tables = []
    for t in range(p):
        table = {"a": (0, 0), "b": (1, 1)}
        for x in range(n):
            table[str(x)] = (0, 1) if witness_slopes[t * n + x] == 1 else (1, 0)
        tables.append(table)
    result = _result(n, suffixes, witness_cuts, tables, readout,
                     Fraction(best, len(suffixes)))
    result.update(by_cut=cut_scores, matches_threshold=(best > 0) == (n <= p))
    return result


def _ternary(n, suffixes):
    # Distinct states after a,b can be relabelled 0,1, since the two initial
    # maps are free. Equal states give zero. Enumerate all 27^n suffix tables
    # and optimize the readout by matching each state's signed count.
    best = -1
    for maps in product(product(range(3), repeat=3), repeat=n):
        counts = [0, 0, 0]
        for word, parity in suffixes:
            a, b = 0, 1
            for x in word:
                a, b = maps[x][a], maps[x][b]
            counts[a] += parity
            counts[b] -= parity
        value = sum(map(abs, counts))
        if value > best:
            best = value
            readout = tuple(1 if c >= 0 else -1 for c in counts)
            table = {"a": (0,) * 3, "b": (1,) * 3}
            table.update({str(x): m for x, m in enumerate(maps)})
    return _result(n, suffixes, (), [table], readout, Fraction(best, 2 * len(suffixes)))


def run():
    two_state, three_state = [], []
    for n in (2, 3, 4):
        suffixes = list(_suffixes(n))
        two_state.extend(_binary(n, p, suffixes) for p in range(1, n + 1))
        if n <= 3:
            three_state.append(_ternary(n, suffixes))
    return dict(two_state=two_state, three_state=three_state,
                all_match=all(r["matches_threshold"] for r in two_state))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
