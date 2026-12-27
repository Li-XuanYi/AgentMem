"""Post hoc matched-menu experiment for the known selector posterior."""

import argparse
import json
from fractions import Fraction
from math import comb, factorial
from pathlib import Path
from random import Random

from .design import Atom, Equations, bit, bits, synthesize
from .policy import advance, decide, intervention, keep, law_of, selected, thin
from .study import credit, task


def menu(m, d):
    """Measure x0 and the adjacent XORs with identical fragment lengths."""
    if m < 2 or d < 2:
        raise ValueError("padding requires at least two pairs and two roles")
    factors = []
    for j in range(d):
        # Split the padding across both sides of pair 1. Neither is complete.
        letters = (d+j, (2+j % 2)*d+j)
        factors.append(Atom(1, sum(1 << e for e in letters), letters))
    tests = [synthesize(2*m*d, factors)]
    rows = [1] + [3 << i for i in range(m-1)]
    tests.extend(intervention(m, d, row) for row in rows[1:])
    assert len({tuple(map(len, t.fragments)) for t in tests}) == 1
    assert len(tests[0].fragments) == 2**d
    return rows, tests


def greedy_order(rows, d):
    """Only the row span affects the number of live bits. Zero RHS suffices."""
    m = len(rows)
    known = Equations()
    pending = list(range(m))
    order = []
    while pending:
        def gain(i):
            candidate = Equations()
            candidate.pivots = known.pivots.copy()
            candidate.add(rows[i], 0)
            return len(keep(known, m, d)) - len(keep(candidate, m, d))

        chosen = max(pending, key=gain)
        pending.remove(chosen)
        known.add(rows[chosen], 0)
        order.append(chosen)
    return order


def random_curve(m, d):
    """Expected prefix before the first missing item in a uniform q-subset."""
    return [d*(2*m - Fraction(q, m-q+1)) for q in range(m+1)]


def trial(rows, tests, d, seed, length):
    """Replay every subset transition, sharing each task transcript by ID."""
    rng = Random(seed)
    m = len(rows)
    k = 2*m*d
    secret = rng.randrange(1 << m)
    law = law_of(k, d, selected(secret, m))
    trajectory = [rng.randrange(k) for _ in range(length)]
    transcripts = [task(k, d, law, t, rng) for t in tests]
    for row, obs in zip(rows, transcripts):
        assert len(obs) == 2**d and credit(obs) == bit(secret, row)

    # At depth q every path has consumed the same q chunks of the live job.
    # Check every incoming edge against both its peers and evaluator replay.
    states = [(list(range(k)), 0)]
    for subset in range(1, 1 << m):
        q = subset.bit_count()
        start, stop = (q-1)*length//m, q*length//m
        eq = Equations()
        for i in bits(subset):
            eq.add(rows[i], credit(transcripts[i]))
        assert len(eq.pivots) == q
        active = keep(eq, m, d)
        reference = advance(active, 0, trajectory[:stop])
        for i in bits(subset):
            old, previous = states[subset ^ (1 << i)]
            updated = advance(old, previous, trajectory[start:stop])
            state = thin(old, active, updated)
            assert state == reference
        states.append((active, state))

    learned = eq.solution()
    assert learned == secret
    full, initial = states[0]
    oracle = advance(full, initial, trajectory)
    assert decide(active, state, learned, m, d) == decide(full, oracle, secret, m, d)
    return [len(active) for active, _ in states]


def curve(sizes, order):
    subset = 0
    result = [sizes[0]]
    for i in order:
        subset |= 1 << i
        result.append(sizes[subset])
    return result


def study(m=8, d=3, runs=16, length=2048):
    if runs < 1 or length < 1:
        raise ValueError("runs and live job length must be positive")
    rows, tests = menu(m, d)
    greedy = greedy_order(rows, d)
    reverse = list(reversed(greedy))
    expected = random_curve(m, d)
    seeds = range(28000, 28000+runs)
    for seed in seeds:
        sizes = trial(rows, tests, d, seed, length)
        totals = [0]*(m+1)
        for subset, size in enumerate(sizes):
            totals[subset.bit_count()] += size
        assert [Fraction(n, comb(m, q)) for q, n in enumerate(totals)] == expected
        assert curve(sizes, greedy) == [d*(2*m-q) for q in range(m+1)]
        assert curve(sizes, reverse) == [2*m*d]*m + [m*d]

    # study.task generates a 32-event private history before each probe.
    sent = tests[0].events
    costs = dict(sent_events=sent, initial_events=32, total_events=32+sent,
                 feedback_bits=len(tests[0].fragments))
    return dict(post_hoc=True, pairs=m, degree=d, runs=runs, first_seed=seeds[0],
                live_job_events=length, menu_rows=rows, greedy=greedy, reverse=reverse,
                per_task=costs, per_order={k: m*v for k, v in costs.items()},
                permutations=factorial(m), subsets_per_run=2**m,
                transitions_per_run=m*2**(m-1),
                active_bits=dict(greedy=curve(sizes, greedy), reverse=curve(sizes, reverse),
                                 uniform_exact=[str(v) for v in expected]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    text = json.dumps(study(), indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(text, encoding="utf-8")
    print(text, end="")
