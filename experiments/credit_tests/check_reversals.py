"""Exact finite checks for the X1 bounds. No benchmark data or training."""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product


def eliminated(outcomes):
    """Fraction removed in expectation by full feedback under a uniform prior."""
    n = len(outcomes)
    return 1 - sum(Fraction(c, n) ** 2 for c in Counter(outcomes).values())


def reverses_against(row, i, j):
    before, after = row[i]
    return before != after and row[j] == before * 2


def check(left, right):
    """Two rooms, one pair of histories in each. Return D, E[G] and joint G."""
    n = len(left)
    if n < 2 or n != len(right):
        raise ValueError("both rooms need the same set of at least two programs")
    repeated = repeated_directed = 0
    for i, j in permutations(range(n), 2):
        repeated += left[i] != left[j] and right[i] != right[j]
        repeated_directed += reverses_against(left, i, j) and reverses_against(right, i, j)
    d = Fraction(repeated_directed, n * (n - 1))
    overlap = Fraction(repeated, n * (n - 1))
    rate = Fraction(n - 1, n)
    mean = (eliminated(left) + eliminated(right)) / 2
    joint = eliminated(tuple(zip(left, right)))
    if not 2 * rate * d <= mean <= min(Fraction(3, 4), 1 - 2 * rate * d):
        raise AssertionError(("bounds", left, right))
    if 2 * d > overlap or joint != 2 * mean - rate * overlap:
        raise AssertionError(("overlap", left, right))
    return d, mean, joint


def main():
    for n in (2, 3, 4):
        rows = tuple(product(("00", "01", "10", "11"), repeat=n))
        for left, right in product(rows, repeat=2):
            check(left, right)
        print(f"{n} programs, {len(rows)**2} tables checked")

    first = ("01", "00", "00")
    second = ("01", "00", "10")
    i = ("00", "00", "01", "01")
    j = ("00", "01", "00", "01")
    print("Example | D | mean elimination | joint elimination")
    for name, left, right in (
        ("A3", first, first), ("B3", second, second), ("A4", i, i),
        ("B4", i, j), ("B4-reversed", j, tuple(reversed(j))),
    ):
        print(name, *map(str, check(left, right)), sep=" | ")


if __name__ == "__main__":
    main()
