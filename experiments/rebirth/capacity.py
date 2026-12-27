"""Finite certificates for the adaptive capacity theorem."""

from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path

from .bank import Law, allocation_cdf, capacity_cdf


def verify():
    bounds, splits = 0, 0
    for d, r, b in product((2, 3, 5), range(1, 5), range(7)):
        choices = [c for c in product(range(b+1), repeat=r) if sum(c) <= b]
        h = 8
        law = Law(h, d, r, b)
        for t in range(h):
            bounds += 1
            assert min(allocation_cdf(d, c, t) for c in choices) == capacity_cdf(d, r, b, t)
        for k in range(b+1):
            left, right = Law(h, d, 1, k), Law(h, d, r-1, b-k)
            def joint(t):
                return left.cdf(t) * right.cdf(t)

            # Mixture over parent ranks. Reconstruct the entire joint mass of daughters.
            mass = [[Q(0) for _ in range(h+1)] for _ in range(h+1)]
            for m in range(1, h+1):
                for top in range(1, m+1):
                    overlap = (min(law.cdf(m), joint(top))
                               - max(law.cdf(m-1), joint(top-1)))
                    if overlap <= 0:
                        continue
                    factor = Q(overlap, joint(top) - joint(top-1))
                    for i, j in [(top, y) for y in range(top+1)] + [(x, top) for x in range(top)]:
                        mass[i][j] += factor * (left.cdf(i)-left.cdf(i-1)) * (right.cdf(j)-right.cdf(j-1))
            for i, j in product(range(h+1), repeat=2):
                assert mass[i][j] == (left.cdf(i)-left.cdf(i-1)) * (right.cdf(j)-right.cdf(j-1))
            splits += 1
    return dict(bounds=bounds, independent_splits=splits)


def report(h=512, d=16):
    rows = []
    for r, b in [(1, 4), (2, 4), (4, 4), (4, 16), (8, 16), (16, 16)]:
        methods = {"adaptive": lambda t: capacity_cdf(d, r, b, t),
                   "reserve_all": lambda t: allocation_cdf(d, [b] * r, t),
                   "two_resets": lambda t: allocation_cdf(d, [t] * r, t),
                   "even": lambda t: allocation_cdf(d, [b // r + int(i < b % r) for i in range(r)], t)}
        rows.append({"r": r, "b": b, **{key: float(sum(1-cdf(t) for t in range(h)))
                                        for key, cdf in methods.items()}})
    return dict(certificate=verify(), horizon=h, d=d, costs=rows)


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report(), indent=2) + "\n", encoding="utf-8")
