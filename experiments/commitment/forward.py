"""Count labelled deck permutations in the order of first visits to positions."""

from fractions import Fraction
from math import factorial


def settle(ranks, rule):
    """Each rank is (unseen, remembered and uncollected). Cashing pairs is free."""
    # Ranks without unseen cards never affect exploration, even if left to the end.
    active = [(u, h) for u, h in ranks if u]
    if rule == "eager":
        active = [(u, h % 2) for u, h in active]
    elif rule == "cap13":
        active = [(u, 1 if h == 3 else h) for u, h in active]
        while sum(h for _, h in active) > 13:
            # Once triples are reduced, (2, 2) is the only remaining pair type.
            active[active.index((2, 2))] = (2, 0)
    elif rule != "defer":
        raise ValueError(rule)
    return tuple(sorted(active))


def turns(state):
    """Yield successor, number of fresh flips, failure count and multiplicity."""
    # Indices distinguish ranks with identical counts. Mismatches use ordered i,j.
    for i, (u, h) in enumerate(state):
        next_ranks = list(state)
        if h:
            next_ranks[i] = (u - 1, h - 1)
            yield next_ranks, 1, 0, u
            continue

        assert u >= 2
        next_ranks[i] = (u - 2, 0)
        yield next_ranks, 2, 0, u * (u - 1)
        for j, (v, k) in enumerate(state):
            if j != i:
                mismatch = list(state)
                mismatch[i] = (u - 1, 1)
                mismatch[j] = (v - 1, k + 1)
                yield mismatch, 2, 1, u * v


def expected_failures(rule, rank_count=13):
    """Return the exact expected number of mismatches for the named rule."""
    aliases = {"delayed": "defer", "immediate": "eager", "threshold": "cap13"}
    rule = aliases.get(rule, rule)
    n = 4 * rank_count
    suffixes = [factorial(u) for u in range(n + 1)]
    # layers[u][state] = (ordered prefixes reaching state, total failures so far)
    layers = [{} for _ in range(n + 1)]
    layers[n][((4, 0),) * rank_count] = (1, 0)
    for remaining in range(n, 0, -1):
        for state, (prefixes, failures) in layers[remaining].items():
            assert sum(u for u, _ in state) == remaining
            for ranks, drawn, miss, ways in turns(state):
                target = settle(ranks, rule)
                bucket = layers[remaining - drawn]
                count, total = bucket.get(target, (0, 0))
                bucket[target] = (
                    count + prefixes * ways,
                    total + (failures + miss * prefixes) * ways,
                )
        layers[remaining].clear()
        # Each turn consumes one or two new cards. All remaining prefixes, with
        # their suffixes, must cover exactly n! permutations after each layer.
        assert sum(
            count * suffixes[u]
            for u, layer in enumerate(layers)
            for count, _ in layer.values()
        ) == suffixes[n]
    assert set(layers[0]) == {()}
    count, total = layers[0][()]
    assert count == suffixes[n]
    return Fraction(total, count)


if __name__ == "__main__":
    for policy in ("defer", "eager", "cap13"):
        assert expected_failures(policy, 1) == 0
        value = expected_failures(policy)
        print(f"{policy:10s} {value} = {float(value):.15f}")
