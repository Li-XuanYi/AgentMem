"""Check the unknown-window theorem. No model, third-party library or user data."""
from collections import Counter
from functools import lru_cache
from itertools import product
from fractions import Fraction
import json


@lru_cache(None)
def families(h):
    """Generate all upward closed sets by their two slices."""
    if h == 0:
        return (frozenset(), frozenset([0]))
    half = 1 << (h - 1)
    return tuple(a | frozenset(x + half for x in b) for a in families(h - 1)
                 for b in families(h - 1) if a <= b)


@lru_cache(None)
def split(u, half):
    return (frozenset(t for t in u if t < half),
            frozenset(t - half for t in u if t >= half))


def coefficients(rows, keep):
    data = list(rows)
    stride = 1
    while stride < len(data):
        for j in range(len(data)):
            if j & stride:
                data[j] ^= data[j - stride]
        stride *= 2
    return {t: data[t] for t in keep}


def step(state, u, half, selected, available, get_sibling):
    """Public parameters and one current flag only. No future path or schedule."""
    zero, one = split(u, half)
    if available and one != zero:
        known = coefficients(get_sibling(), one)
        return {t: known[t] ^ state[half + t] for t in one}, one
    return {t: state[t] ^ (state[half + t] if selected else 0) for t in zero}, zero


def replay(data, initial, family, target, pattern, h):
    state, u = initial, family
    calls = []
    for bit in reversed(range(h)):
        half = 1 << bit
        side = (target >> bit) & 1
        ok = (pattern >> bit) & 1

        def fetch():
            assert ok and bit not in calls
            calls.append(bit)
            start = ((target ^ half) >> bit) << bit
            return data[start:start + half]

        state, u = step(state, u, half, side, ok, fetch)
        assert state.keys() == u and len(state) <= len(initial)
    return state.get(0), len(calls)


def exposed_mask(h, addr, pattern):
    # All addresses whose FIRST different bit is a readable branch.
    return sum(1 << i for i in range(1 << h) if i != addr and
               pattern & (1 << ((i ^ addr).bit_length() - 1)))


def checks(h=3):
    n = 1 << h
    inputs = [tuple((i >> j) & 1 for j in range(n)) for i in range(1 << n)]
    count = Counter()
    for u in families(h):
        root = [coefficients(data, u) for data in inputs]
        ids = [tuple(msg[t] for t in sorted(u)) for msg in root]
        assert len(set(ids)) == 1 << len(u)
        for addr, s in product(range(n), repeat=2):
            mask = exposed_mask(h, addr, s)
            possible = {}
            for i, data in enumerate(inputs):
                result, calls = replay(data, root[i], u, addr, s, h)
                assert result == (data[addr] if s in u else None)
                count["recoveries" if s in u else "explicit_missing"] += 1
                count["checks"] += 1
                # Independent of the decoder: even supplying all available old bytes.
                view = (ids[i], i & mask)
                possible[view] = possible.get(view, 0) | (1 << data[addr])
            if s not in u:
                assert all(out == 3 for out in possible.values())
                count["per_input_ambiguity"] += len(inputs)
            else:
                assert all(out in (1, 2) for out in possible.values())
            # For every triggering live prefix, a suffix exists for which
            # deleting this call makes the target ambiguous on EVERY input.
            suffixes = u
            for k in reversed(range(h)):
                zero, one = split(suffixes, 1 << k)
                if s & (1 << k) and one != zero:
                    prefix = (s >> (k + 1)) << (k + 1)
                    witness = prefix | next(iter(one - zero))
                    assert witness not in u and witness | (1 << k) in u
                    count["critical_prefix_witnesses_with_repetition"] += 1
                suffixes = one if s & (1 << k) else zero
    return {"height": h, "families": len(families(h)), **count}


def nonlinear_check():
    # For h=2 enumerate all possible one-message preimages, including nonlinear ones.
    n = 4
    outputs = []
    for family in families(2):
        conflict = set()
        for i, j in product(range(16), repeat=2):
            if i >= j:
                continue
            diff = i ^ j
            if any((diff >> a) & 1 and not (diff & exposed_mask(2, a, s))
                   for a in range(n) for s in family):
                conflict.add((i, j))
        bad = [0] * 16
        for i, j in conflict:
            bad[i] |= 1 << j
        max_size = 0
        for subset in range(1 << 16):
            if subset.bit_count() <= max_size:
                continue
            if all(not (subset & bad[i]) for i in range(16) if subset & (1 << i)):
                max_size = subset.bit_count()
        assert max_size == 1 << (n - len(family))
        outputs.append([len(family), max_size])
    return outputs


def planning(h, p, correlated=False):
    """Exact small-family search. One fixed plan per distribution before the episode."""
    n = 1 << h
    def probability(s):
        if correlated:
            return p if s == n - 1 else 1 - p if s == 0 else 0
        return p**s.bit_count() * (1 - p)**(h - s.bit_count())
    best = None
    for u in families(h):
        if len(u) > n // 2:
            continue
        coverage = sum(probability(s) for s in u)
        reads = 0
        traffic = 0
        for s in range(n):
            current = u
            for k in reversed(range(h)):
                zero, one = split(current, 1 << k)
                ok = s & (1 << k)
                if ok and zero != one:
                    reads += probability(s)
                    traffic += probability(s) * (1 << k)
                current = one if ok else zero
        candidate = (coverage, -reads, -traffic)
        if best is None or candidate > best[0]:
            best = candidate, u
    (cov, calls, traffic), u = best
    return {"p": float(p), "joint": "all_or_none" if correlated else "independent",
            "guaranteed_patterns": [format(s, f"0{h}b") for s in sorted(u)],
            "coverage": float(cov), "expected_calls": float(-calls),
            "expected_blocks": float(-traffic)}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    experiments = [planning(3, Fraction(a, 5), b) for a, b in [(1, False), (4, False), (4, True)]]
    assert [r["coverage"] for r in experiments] == [0.2, 0.896, 0.8]
    print(json.dumps({"exhaustive": checks(), "nonlinear_bound_h2": nonlinear_check(),
                      "planning": experiments}, indent=2))
