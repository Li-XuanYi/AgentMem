"""Exact finite-law verification. The independent oracle enumerates all reset bits."""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
import json
from pathlib import Path

from .tape import allocation, tail


def truth(d, t, menu):
    out = Counter()
    for bits in product((0, 1), repeat=t):
        probability = Q((d-1)**(t-sum(bits)), d**t)
        resets = []
        for length, bit in enumerate(bits, start=1):
            if bit:
                resets.append(length)
                if length not in menu or len(resets) == 2:
                    break
        out[length, tuple(resets)] += probability
    return out


def compressed(d, k, t, menu):
    out = Counter()
    for m in range(1, t+1):
        for length, earlier, empty, mass in allocation(d, k, t, m, menu & set(range(1, m+1))):
            weights = {x: 1 for x in earlier}
            if empty:
                weights[0] = d - 1
            for x, w in weights.items():
                a = Q(mass, d**m) * Q(w, sum(weights.values()))
                history = (x,) if x else ()
                if length == t:
                    out[length, history] += a * Q(d-1, d)
                    a /= d
                out[length, history+(length,)] += a
    return out


def check(max_t=7):
    checked, mismatches = 0, 0
    for t in range(1, max_t + 1):
        for d in (2, 3, 5):
            for n in range(t+1):
                for seq in combinations(range(1, t+1), n):
                    menu = set(seq)
                    reference = truth(d, t, menu)
                    for k in range(n, t+1):
                        checked += 1
                        candidate = compressed(d, k, t, menu)
                        mismatches += int(candidate != reference or sum(candidate.values()) != 1)
    return dict(max_t=max_t, laws=checked, mismatches=mismatches)


def table():
    output = []
    for t in (32, 4096):
        for d in (4, 16, 64):
            q = Q(d-1, d)
            for k in (0, 1, 4, 16, t):
                # E[min(C,t)] = sum P(C>j), j from 0 to t-1.
                value = d * (1 - q**t)
                if k:
                    m = min(k, t-1)
                    value += d * (1 - q**m) - m * q**(t-1)
                output.append(dict(steps=t, d=d, k=k, expected=float(value),
                                   above_64=float(tail(d, 64, k)) if t > 64 else 0))
    return {"exact": check(), "cost": output}


if __name__ == "__main__":
    result = table()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["exact"])
