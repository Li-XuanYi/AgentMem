"""Exact integer check of the finite-horizon bound.

Recurrence from Feng & Meng, arXiv:2611.13760v1, Appendix D.11.
Keep the 'max' in the cited recurrence to test the even-index reduction.
"""

from array import array
from fractions import Fraction
from pathlib import Path
import argparse
import json


def formula(m):
    n = 1 << m
    return Fraction(2*n-1, 4*n+4) if m % 2 else Fraction(n-1, 2*n+1)


def exact(limit):
    prev = array("I", [0])
    for m in range(1, limit+1):
        n = 1 << m
        half = n//2
        layer = array("I", [0])*(half+1)
        best, denominator, arg = 0, 1, 0
        for i in range(1, half+1):
            a = prev[min(i, half-i)]+i
            if i % 2 == 0:
                reuse = 2*prev[i//2]
                score = max(a, reuse)
                if score != reuse:
                    raise AssertionError("even-index reduction")
            else:
                score = a
            layer[i] = score
            num, den = score*score, 4*i*(n-i)
            if num*denominator > best*den:
                best, denominator, arg = num, den, i
        result = Fraction(best, denominator)
        if result != formula(m):
            raise AssertionError((m, result))
        yield dict(m=m, arg=arg, optimum=str(result))
        prev = layer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(list(exact(23)), indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
