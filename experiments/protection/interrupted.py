"""Exact finite checks for a streaming, deviation-limited measurement design."""

import json
from collections import Counter
from fractions import Fraction
from itertools import product

if __package__:
    from .compile_checks import compile_checker, evaluate, truth, words
else:
    from compile_checks import compile_checker, evaluate, truth, words


# Products in the four-element field, with a^2 = a + 1. Addition is XOR.
MUL = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))


def directions(length):
    """Law of the effective prefix direction, summing out discarded history."""
    if length < 1:
        raise ValueError("positive length required")
    law = {(1,): Fraction(1)}
    for time in range(2, length + 1):
        reset = Fraction(3, 4**time - 1)
        new = {(0,) * (time - 1) + (1,): reset}
        for prefix, prob in law.items():
            for c in range(4):
                new[prefix + (c,)] = prob * (1 - reset) / 4
        law = new
    return law


def live_register(path, plan):
    """None starts a new direction. The threshold is separate from this state."""
    state = 0
    for event, coefficient in zip(path, plan, strict=True):
        state = event if coefficient is None else state ^ MUL[coefficient][event]
    return state


def effective(plan):
    last = max(t for t, c in enumerate(plan) if c is None)
    return (0,) * last + (1,) + plan[last + 1:]


def verify_prefixes(length):
    """Every possible schedule has exactly 1/4 deviations at this length."""
    for suffix in product((None, 0, 1, 2, 3), repeat=length - 1):
        plan = (None,) + suffix
        direction = effective(plan)
        sizes = Counter()
        for path in words(length):
            result = live_register(path, plan)
            assert result == live_register(path, direction)
            sizes[result] += 1
        assert list(sorted(sizes.values())) == [4 ** (length - 1)] * 4


def design(length):
    """Enumerate the support of the random plan, not sampled training logs."""
    law = directions(length)
    n = 4**length
    repeats = (n - 1) // 3
    pair_count = (n // 4 - 1) // 3
    assert len(law) == repeats
    assert set(law.values()) == {Fraction(1, repeats)}
    blocks = []
    for direction in law:
        groups = [set() for _ in range(4)]
        for x in words(length):
            groups[live_register(x, direction)].add(x)
        blocks.extend(groups)
    # Equal off-diagonal entries certify isotropy after centering.
    counts = Counter((a, b) for group in blocks for a in group for b in group)
    for x in words(length):
        for y in words(length):
            assert counts[x, y] == (repeats if x == y else pair_count)
    return blocks


def recover(length, blocks):
    """Enumerate exact population expectations. The learner sees arm means."""
    paths = list(words(length))
    n = len(paths)
    # Default is -1. An assigned hyperplane writes +1 on its members.
    base = sum(truth(x) == -1 for x in paths)
    changes = []
    for group in blocks:
        wins = sum(truth(x) == (1 if x in group else -1) for x in paths)
        changes.append(wins - base)  # N times the change of mean reward
    repeats = (n - 1) // 3
    pair_count = (n // 4 - 1) // 3
    total = Fraction(sum(changes), repeats)
    values = {}
    for x in paths:
        local = sum(d for d, group in zip(changes, blocks, strict=True) if x in group)
        values[x] = (local - pair_count * total) / (repeats - pair_count)
    return values


def run():
    values = {}
    report = {}
    for length in (1, 2, 3):
        verify_prefixes(length)
        blocks = design(length)
        estimates = recover(length, blocks)
        assert all(estimates[x] == truth(x) for x in estimates)
        values.update(estimates)
        n = 4**length
        report[length] = {
            "paths": n, "policies_plus_default": len(blocks) + 1,
            "deviations_per_policy": n // 4,
            "reset": str(Fraction(3, n - 1)) if length > 1 else "initial",
            "centered_min_eigenvalue": str(Fraction(3, 4 * n * (n - 1))),
        }
    checker = compile_checker(values)
    assert checker is not None
    return {"population_only": report, "length_16": evaluate(checker, 16)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
