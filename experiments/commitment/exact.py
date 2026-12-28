"""Integer Bellman calculation for a uniformly shuffled Concentration deck.

Run with python -m experiments.commitment.exact for the 52-card JSON report.
The objective is expected failed turns before all pairs have been collected.
No environment state, sampling or floating-point comparisons are used.
"""

import json
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import factorial


# Each entry describes one rank as (unseen, known but uncollected).
CLASSES = ((4, 0), (3, 1), (2, 2), (1, 3), (2, 0), (1, 1))
State = tuple[int, ...]  # Number of ranks in each class.


@dataclass(frozen=True)
class Result:
    value: Fraction
    nonterminal_states: int
    compared_states: int
    compared_first_flip_branches: int
    strict_improvements_over_defer: int


def _move(state: State, i: int, unseen: int, known: int) -> State:
    """Move one rank. With zero unseen copies all remaining pairs are free."""
    counts = list(state)
    assert counts[i] > 0
    counts[i] -= 1
    if unseen:
        counts[CLASSES.index((unseen, known))] += 1
    else:
        assert known % 2 == 0
    return tuple(counts)


def _held(state: State) -> int:
    return sum(n * b for n, (_, b) in zip(state, CLASSES))


def solve(
    unseen: tuple[int, ...],
    known: tuple[int, ...] | None = None,
    *,
    policy: str = "best",
    capacity: int | None = None,
) -> Result:
    """Evaluate a turn boundary with per-rank counts, each totaling 0, 2 or 4.

    best minimizes failures. defer uses a known mate after an unseen first
    flip when possible, otherwise it takes another unseen card. eager also
    collects every known pair immediately. capped clears surplus known pairs
    to fit a persistent location budget, excluding the current turn's scratch
    space. overflow returns the probability eager ever exceeds that budget
    after cleanup, instead of an expected failure count.
    """
    if policy not in {"best", "defer", "eager", "capped", "overflow"}:
        raise ValueError(f"Unknown policy: {policy}")
    if known is None:
        known = (0,) * len(unseen)
    eager = policy in {"eager", "overflow"}
    initial = [0] * len(CLASSES)
    for u, b in zip(unseen, known, strict=True):
        if u < 0 or b < 0 or u + b not in (0, 2, 4):
            raise ValueError("Each rank needs 0, 2 or 4 total remaining copies")
        if u:
            initial[CLASSES.index((u, b % 2 if eager else b))] += 1
    if policy in {"capped", "overflow"}:
        if capacity is None or capacity < 0:
            raise ValueError("Supply a nonnegative capacity")
        if policy == "capped" and capacity < sum(initial):
            raise ValueError("capped needs at least one slot per active rank")
    elif capacity is not None:
        raise ValueError("Only capped and overflow take a capacity")

    fact = [factorial(i) for i in range(sum(unseen) + 1)]
    states = comparisons = improvements = 0

    def reveal(state: State, i: int) -> State:
        u, b = CLASSES[i]
        return _move(state, i, u - 1, (b + 1) % 2 if eager else b + 1)

    def value(state: State) -> int:
        if policy == "capped":
            # (1,3) needs only one mate. After this cleanup an excess
            # implies some (2,2) rank, whose pair can be banked for space.
            while state[3]:
                state = _move(state, 3, 1, 1)
            while _held(state) > capacity:
                state = _move(state, 2, 2, 0)
        return weighted(state)

    @cache
    def weighted(state: State) -> int:
        """U! times the value. The first flip is always an unseen position."""
        nonlocal states, comparisons, improvements
        remaining = sum(n * u for n, (u, _) in zip(state, CLASSES))
        if not remaining:
            return 0
        states += 1
        if policy == "overflow" and _held(state) > capacity:
            return fact[remaining]
        total = 0
        for i, ((u, b), count) in enumerate(zip(CLASSES, state)):
            if not count:
                continue
            # Each candidate below has denominator (U-1)!. Defer's choice
            # is first in the list, including when there is only one unseen.
            options = []
            if b:
                options.append(value(_move(state, i, u - 1, b - 1)))
            if remaining > 1 and (not b or policy == "best"):
                # Second unseen flip: u-1 cards match the first rank.
                second = 0
                if u > 1:
                    second += (u - 1) * value(_move(state, i, u - 2, b))
                missed = 0 if policy == "overflow" else fact[remaining - 2]
                first_seen = reveal(state, i)
                for j, ((v, _), ranks) in enumerate(zip(CLASSES, state)):
                    # Other ranks in the same class are also mismatches.
                    copies = (ranks - int(i == j)) * v
                    if copies:
                        second += copies * (missed + value(reveal(first_seen, j)))
                options.append(second)
            if policy == "best":
                # Repeating the first index reveals just one new card.
                options.append(fact[remaining - 1] + value(reveal(state, i)))
                comparisons += 1
                improvements += int(min(options) < options[0])
            total += count * u * min(options)
        return total

    mean = Fraction(value(tuple(initial)), fact[-1])
    weighted.cache_clear()
    return Result(mean, states, states if policy == "best" else 0, comparisons, improvements)


def report() -> dict:
    """Calculate original Hard returns. Each failure costs 1/N and reveals
    two new cards under these fixed rules, so all finish within 2N flips.
    The unrestricted minimum gives an upper bound, attained if defer ties.
    """
    deck = (4,) * 13
    n = sum(deck)
    rules = {}
    optimum = solve(deck)
    for policy, cap in (("best", None), ("defer", None), ("eager", None),
                        ("capped", 13), ("capped", 16), ("capped", 26)):
        result = optimum if policy == "best" else solve(deck, policy=policy, capacity=cap)
        reward = 1 - result.value / n
        gap = (result.value - optimum.value) / n
        if policy == "defer" and (gap or optimum.strict_improvements_over_defer):
            raise ArithmeticError("Defer did not attain the unrestricted minimum")
        name = policy if cap is None else f"{policy}_{cap}"
        rules[name] = {
            "expected_failures_exact": str(result.value),
            "expected_failures": float(result.value),
            "expected_return_exact": str(reward),
            "expected_return": float(reward),
            "gap_exact": str(gap),
            "gap": float(gap),
            "nonterminal_states": result.nonterminal_states,
        }
    overflow = {}
    for cap in (8, 10, 11, 12, 13):
        prob = solve(deck, policy="overflow", capacity=cap).value
        overflow[str(cap)] = {
            "probability_exact": str(prob),
            "probability": float(prob),
            "return_difference_bound": float(2 * prob),
        }
    return {
        "cards": n,
        "horizon": 2 * n,
        "compared_states": optimum.compared_states,
        "compared_first_flip_branches": optimum.compared_first_flip_branches,
        "strict_improvements_over_defer": optimum.strict_improvements_over_defer,
        "rules": rules,
        "eager_overflow": overflow,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
