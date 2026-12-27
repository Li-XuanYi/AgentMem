"""Exact finite checks for the one-bit bounds in BLIND.md. Standard library only."""

import argparse
import json
from fractions import Fraction
from itertools import product
from pathlib import Path


REPORT = Path(__file__).with_suffix(".json")
ROWS = tuple(product((0, 1), repeat=3))


def bounds(r):
    """Sharp single-episode values, for r >= 1 and an independent uniform query."""
    if r < 1:
        raise ValueError("At least one compression is required")
    return {
        "tv_null": Fraction(2, 3) ** (r + 2),
        "tv_pair": Fraction(2, 3) ** (r + 1),
        "chi2_null": Fraction(4**r, 9**r - 1),
        "accuracy": Fraction(2, 3) + Fraction(1, 3 ** (r + 1)),
    }


def advance(tables, per_residue):
    """Enumerate all 64 bit updates on each distinct table of B=1 counts."""
    result = set()
    for table in tables:
        # Column x rotates the counts of old partial sums by x modulo 3.
        rotations = [table[-x:] + table[:-x] for x in range(3)]
        for zero, one in product(ROWS, repeat=2):
            counts = [0, 0, 0]
            for x, column in enumerate(rotations):
                for s, n in enumerate(column):
                    counts[s] += zero[x] * (per_residue - n) + one[x] * n
            result.add(tuple(counts))
    return result


def records(table, per_residue):
    """Integer masses on (B, q, Y), with common denominator 27 * per_residue.

    The three laws use the original mapping, an independent uniform label,
    and the reflected mapping. With action B, reward reveals Y exactly.
    """
    real, null, mirror = [], [], []
    for row in (table, tuple(per_residue - n for n in table)):
        count = sum(row)
        for q, n in enumerate(row):
            real.extend((3 * n, 3 * (count - n)))
            null.extend((count, 2 * count))
            mirror.extend((3 * row[-q], 3 * (count - row[-q])))
    return real, null, mirror


def metrics(table, per_residue):
    """Read the divergences and the best binary decision directly from masses."""
    real, null, mirror = records(table, per_residue)
    size = sum(real)

    def tv(other):
        return Fraction(sum(abs(a - b) for a, b in zip(real, other)), 2 * size)

    chi2 = Fraction(0)
    for mass, reference in zip(real, null):
        if reference:
            chi2 += Fraction((mass - reference) ** 2, reference * size)
        elif mass:
            raise ArithmeticError("Positive mass outside the null support")
    correct = sum(max(yes, no) for yes, no in zip(real[::2], real[1::2]))
    return {
        "tv_null": tv(null),
        "tv_pair": tv(mirror),
        "chi2_null": chi2,
        "accuracy": Fraction(correct, size),
    }


def enumerate_maxima(last):
    """No analytic bounds or Fourier coordinates enter the enumeration."""
    tables = set(ROWS)
    per_residue = 1
    for r in range(1, last + 1):
        if r > 1:
            tables = advance(tables, per_residue)
            per_residue *= 3
        best = {}
        for table in tables:
            for name, value in metrics(table, per_residue).items():
                best[name] = max(value, best.get(name, 0))
        yield r, len(tables), best


def report(last=6):
    rows = []
    for r, count, maxima in enumerate_maxima(last):
        if maxima != bounds(r):
            raise ArithmeticError(f"Unexpected maxima at r={r}: {maxima}")
        rows.append({
            "r": r,
            "distinct_tables": count,
            **{name: str(value) for name, value in maxima.items()},
        })
    return {
        "alphabet": [0, 1, 2],
        "pair": "identity vs negation modulo 3",
        "method": "exact integer counts, all deterministic time-dependent bit updates",
        "maxima": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Regenerate blind.json")
    mode.add_argument("--check", action="store_true", help="Compare to blind.json")
    args = parser.parse_args()
    data = report()
    rendered = json.dumps(data, indent=2) + "\n"
    if args.write:
        REPORT.write_bytes(rendered.encode("utf-8"))
    elif args.check:
        if REPORT.read_text(encoding="utf-8") != rendered:
            raise SystemExit("blind.json differs from the exact enumeration")
        print(f"Verified all four maxima for r=1..{len(data['maxima'])}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
