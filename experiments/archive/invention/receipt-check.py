"""Exact checks of signed Doob increment spans. Uses only the Python standard library."""
import json
from collections import Counter
from itertools import combinations
from math import comb, gcd
from pathlib import Path


def rank(rows):
    basis = {}
    for row in rows:
        w = list(row)
        for j in range(len(w)):
            if not w[j]:
                continue
            if j not in basis:
                basis[j] = w
                break
            b = basis[j]
            w = [b[j] * u - w[j] * v for u, v in zip(w, b)]
            scale = gcd(*w) or 1
            w = [u // scale for u in w]
    return len(basis)


def stats(h, positive):
    n = 1 << h
    assert len(positive) == n // 2
    # Leaves are indexed by binary prefixes, with the first choice at the MSB.
    m = [0] * n + [-n] * n
    for i in positive:
        m[n + i] = n
    for i in range(n - 1, 0, -1):
        m[i] = (m[2 * i] + m[2 * i + 1]) // 2
    assert m[1] == 0
    sides = [set(), set()]
    for i in range(n, 2 * n):
        d = tuple(m[i >> j] - m[i >> (j + 1)] for j in reversed(range(h)))
        assert sum(d) == m[i]
        sides[int(m[i] > 0)].add(d)
    r = sum(any(m[i] != m[i // 2] for i in range(1 << t, 2 << t))
            for t in range(1, h + 1))
    minus, plus = map(rank, sides)
    assert r + 1 <= minus + plus <= 2 * r
    return r, minus, plus, sum(map(len, sides))


def run():
    out = {"exhaustive_columns": ["r", "rank_minus", "rank_plus", "count"],
           "exhaustive": {}, "examples_columns": ["r", "rank_minus", "rank_plus", "deterministic"],
           "majority": {}, "disjoint": {}}
    for h in range(1, 5):
        n = 1 << h
        counts = Counter(stats(h, p)[:3] for p in combinations(range(n), n // 2))
        assert sum(counts.values()) == comb(n, n // 2)
        out["exhaustive"][h] = [[*k, v] for k, v in sorted(counts.items())]
    for h in range(1, 12, 2):
        a = stats(h, [x for x in range(1 << h) if x.bit_count() > h // 2])
        assert a == (h, h, h, comb(h + 1, (h + 1) // 2))
        out["majority"][h] = a
        if h >= 5:
            k = h // 2
            mask = (1 << k) - 1
            p = [x for x in range(1 << h)
                 if (bool(x & mask) if x >> (2 * k) else (x >> k) == mask)]
            b = stats(h, p)
            assert b == (h, k + 1, k + 1, h + 1)
            out["disjoint"][h] = b
    out["asymmetric"] = stats(5, [0, 1, 3, 9, 16, 18, 19, 20, 21, 23, 24, 25, 26, 29, 30, 31])
    assert out["asymmetric"] == (5, 5, 4, 11)
    out["overlap"] = stats(4, [x for x in range(16) if (bool(x & 3) if x >> 3 else (x >> 1) == 3)])
    assert out["overlap"] == (4, 3, 3, 6)
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    run()
