"""Common late coefficients on a DAG product with a fixed deterministic monitor.

Run with python -B refine-logs/coevolution/quotient.py. The monitor restricts
the information used by the late gate, not the legal history-dependent K.
At a merge the stored hull is an envelope, NOT a set of jointly attainable
node assignments. For a single history [a,b], the read-edge projected lower
endpoint is nondecreasing in a, and the upper endpoint is nondecreasing in b.
Observation edges copy both. Thus min lower and max upper commute with every
outgoing projection. Intersecting the segments from zero to each attainable K
then gives the signed extreme closest to zero in the hull.

The exact family separates deterministic prefix-by-prefix reconstruction of K
from computing this late coefficient. It does not lower-bound randomized
endpoint representations or methods computing the common descendant directly.
"""
import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from envelope import envelope, project
from intervals import EPS, Node, backward, random_graph, validate


def gate(interval):
    lo, hi = interval
    return max(lo, min(0, hi))


def merge(bucket, state, interval):
    lo, hi = interval
    if state in bucket:
        a, b = bucket[state]
        lo, hi = min(a, lo), max(b, hi)
    bucket[state] = (lo, hi)


def quotient(graph, delta, initial=0):
    """Return local viability and reachable hulls, in one pass each way.

    delta(state, node_id, edge_index, destination) must be deterministic.
    The number of projected edges is at most |states| times |edges|.
    """
    validate(graph)
    table = backward(graph)
    if table[0] is None or table[0][0] > EPS or table[0][1] < -EPS:
        return None
    hulls = [{} for _ in graph]
    hulls[0][initial] = (0, 0)
    for i, node in enumerate(graph):
        for state, incoming in hulls[i].items():
            children = project(node, incoming, table)
            for e, ((j, _), interval) in enumerate(zip(node.edges, children)):
                merge(hulls[j], delta(state, i, e, j), interval)
    return table, hulls


def random_check(seed):
    """Compare against actual classification after unmerged history expansion."""
    rng = np.random.default_rng(seed)
    controls = np.random.default_rng(seed + 1)
    records = []
    for depth, target in [(2, 60), (3, 20)]:
        tried = accepted = paths = groups = merged = distinct = 0
        max_error = gate_error = 0.
        while accepted < target and tried < 10000:
            tried += 1
            graph = random_graph(rng, depth)
            full = envelope(graph)
            if full is None:
                continue
            tree, bounds = full
            accepted += 1
            paths += len(tree)
            # A one-state monitor, parity, and a random three-state machine.
            transitions = controls.integers(3, size=(len(graph), 3, 3))
            machines = (lambda q, i, e, j: 0,
                        lambda q, i, e, j: (q + e) % 2,
                        lambda q, i, e, j: int(transitions[i, e, q]))
            for delta in machines:
                _, compressed = quotient(graph, delta)
                labels = [(0, 0)]
                by_state = {}
                for h, node in enumerate(tree):
                    i, q = labels[h]
                    by_state.setdefault((i, q), []).append(bounds[h])
                    for e, (k, _) in enumerate(node.edges):
                        j = graph[i].edges[e][0]
                        assert k == len(labels)
                        labels.append((j, delta(q, i, e, j)))
                assert len(by_state) == sum(map(len, compressed))
                groups += len(by_state)
                for (i, q), rows in by_state.items():
                    a = min(r[0] for r in rows)
                    b = max(r[1] for r in rows)
                    actual = compressed[i][q]
                    merged += int(len(rows) > 1)
                    distinct += int(any(abs(r[0]-a) > EPS or abs(r[1]-b) > EPS
                                        for r in rows))
                    max_error = max(max_error, abs(a-actual[0]), abs(b-actual[1]))
                    # Directly intersect signed attenuation segments across histories.
                    common_lo = max(min(0, r[1]) for r in rows)
                    common_hi = min(max(0, r[0]) for r in rows)
                    gate_error = max(gate_error, abs(gate(actual) - common_lo - common_hi))
        assert accepted == target and max_error < 1e-9 and gate_error < 1e-9
        records.append(dict(read_depth=depth, attempted=tried, accepted=accepted,
                            history_prefixes=paths, groups_across_monitors=groups,
                            merged_groups=merged, groups_with_different_intervals=distinct,
                            max_endpoint_error=float(max_error), max_gate_error=float(gate_error)))
    return records


def family(n):
    """Construct the rational DAG, identifying exits by category across time."""
    p = Q(1, 4*n)
    fork = 3*n
    branch, old_p, old_m, six, six_p, six_m = range(fork+1, fork+7)
    exits = ("++", "--", "+-", "-+", "M+", "M-", "old0", "sixA", "sixB", "B1", "B2")
    out = {name: fork+7+i for i, name in enumerate(exits)}

    def aligned(x, mass):
        names = ("++", "--") if x == 1 else ("+-", "-+")
        return tuple((out[k], mass/2) for k in names)

    def observe(*dest):
        return Node(0, 0, "obs", tuple((j, Q(1, len(dest))) for j in dest))

    def read(edges):
        return Node(0, 0, "read", edges)

    graph = []
    for i in range(n):
        graph.append(observe(3*i+1, 3*i+2))
        for x in (1, -1):
            graph.append(read(aligned(x, p) + ((3*i+3, 1-p),)))
    graph.append(read(((branch, Q(1, 4)), (out["B1"], Q(3, 8)), (out["B2"], Q(3, 8)))))
    graph.append(observe(old_p, old_m, six))
    for x in (1, -1):
        graph.append(read(aligned(x, Q(1, 2)) + ((out["old0"], Q(1, 2)),)))
    graph.append(observe(six_p, six_m))
    for x in (1, -1):
        graph.append(read(aligned(x, Q(3, 10)) +
                          ((out["M+"], Q(1, 20)), (out["M-"], Q(1, 20)),
                           (out["sixA"], Q(2, 5)), (out["sixB"], Q(1, 5)))))
    graph.extend([Node(1, 1), Node(-1, -1), Node(1, -1), Node(-1, 1),
                  Node(1, 0), Node(-1, 0)] + [Node(0, 0)] * 5)

    def exit_bit(q, i, e, j):
        # Only old0 and sixA need the sign of the immediately preceding read.
        return int(j in (out["old0"], out["sixA"]) and i in (old_m, six_m))

    return graph, exit_bit, out


def late_reward(graph, delta, out, gates, six_positive):
    """One illustrative delayed reward: 1{sixA, C=-X}. No reward during the DAG."""
    mass = [Q(0)] * len(graph)
    mass[0] = Q(1)
    base = credit = Q(0)
    means = [Q(0), Q(0)]
    for i, node in enumerate(graph):
        for e, (j, p) in enumerate(node.edges):
            mass[j] += mass[i]*p
            if graph[j].kind != "end":
                continue
            g = gate(gates[j][delta(0, i, e, j)])
            x = 1 if i == six_positive else -1
            # Each exit permits a fair last read under the baseline, tilted
            # only at this last read. The sign of X is available to the scorer.
            for r, z in enumerate((1, -1)):
                probs = [(1+z*g*c)*Q(1, 2) for c in (-1, 1)]
                assert min(probs) >= 0 and sum(probs) == 1
                if j == out["sixA"]:
                    means[r] += mass[i]*p*probs[(1-x)//2]
            if j == out["sixA"]:
                base += mass[i]*p/2
                credit += mass[i]*p*g*(-x)/2
    assert sum(mass[j] for j in out.values()) == 1
    assert means == [base + credit, base - credit]
    return base, credit


def exact(n):
    """Small n: enumerate all surviving histories. Large n: linear DAG pass.

    c=4n, d=c-1. The survivor numerator N_i=d^i s_i satisfies
    N_i=c N_{i-1}-sigma_i d^{i-1}. Thus N_n mod d = -sigma_1 mod d.
    Remove that first summand and divide by d to decode the next symbol.
    Since c=1 mod d and d>=3, both signs differ at every decoding step.
    The magnitude bound (c/d)^n-1 <= 1/3 follows from (1-1/c)^n >= 3/4.
    """
    graph, delta, out = family(n)
    table, hulls = quotient(graph, delta)
    c, d = 4*n, 4*n-1
    fork = 3*n
    assert c % d == 1 and 1 % d != (-1) % d
    assert table[fork+2] == (0, 1) and table[fork+3] == (-1, 0)
    assert table[fork+1] == (0, 0) and table[fork] == (Q(-3, 4), Q(3, 4))
    assert hulls[fork+1] == {0: (0, 0)}
    assert all(isinstance(t, (int, Q)) for states in hulls for h in states.values() for t in h)
    expected = {"++": {0: 1}, "--": {0: 1}, "+-": {0: -1}, "-+": {0: -1},
                "M+": {0: 0}, "M-": {0: 0}, "old0": {0: -1, 1: 1},
                "sixA": {0: Q(-1, 4), 1: Q(1, 4)}, "sixB": {0: 0},
                "B1": {0: 0}, "B2": {0: 0}}
    actual = {name: {bit: gate(h) for bit, h in hulls[j].items()} for name, j in out.items()}
    assert actual == expected
    assert hulls[out["sixA"]] == {0: (-1, Q(-1, 4)), 1: (Q(1, 4), 1)}
    # Erasing the bit also erases the nonzero common gate at the two ambiguous exits.
    def no_bit(q, i, e, j):
        return 0

    _, blind = quotient(graph, no_bit)
    assert all(gate(blind[out[name]][0]) == 0 for name in ("old0", "sixA"))
    for i, expected_b in [(fork+5, (-1, Q(1, 2))), (fork+6, (Q(-1, 2), 1))]:
        assert project(graph[i], (0, 0), table)[-1] == expected_b
    base, credit = late_reward(graph, delta, out, hulls, fork+5)
    _, blind_credit = late_reward(graph, no_bit, out, blind, fork+5)
    assert base == Q(d, c)**n / 60 and credit == base/4 and blind_credit == 0

    numerators = {0} if n <= 14 else None
    denominator = 1
    for i in range(1, n+1):
        if numerators is not None:
            numerators = {c*z - sign*denominator for z in numerators for sign in (-1, 1)}
            assert len(numerators) == 2**i
        denominator *= d
        bound = Q(c**i, denominator) - 1
        assert hulls[3*i] == {0: (-bound, bound)}
        if numerators is not None:
            assert Q(max(numerators), denominator) == bound == Q(-min(numerators), denominator)
    assert bound <= Q(1, 3) < Q(3, 8)
    # For any survivor s, A=0 and B1+B2=(8/3)s. Each B interval
    # intersects zero separately. The two zero choices need not coexist.
    survivors = numerators if numerators is not None else (-denominator*bound, denominator*bound)
    for numerator in survivors:
        s = Q(numerator, denominator)
        a, b1, b2 = project(graph[fork], (s, s), table)
        t = Q(8, 3)*s
        assert a == (0, 0) and b1 == b2 == (max(-1, t-1), min(1, t+1))
        assert gate(b1) == 0
    assert all(hulls[out[name]] == {0: (-1, 1)} for name in ("B1", "B2"))
    return dict(n=n, nodes=len(graph), reachable_product_states=sum(map(len, hulls)),
                required_deterministic_survivor_values=2**n,
                enumerated_survivors=len(numerators) if numerators is not None else 0,
                checked_fork_values=len(survivors), max_abs_s_display=float(bound),
                late_credit_display=float(credit), blind_credit=int(blind_credit))


def run(seed=20261227):
    return dict(seed=seed, monitors=["constant", "edge parity", "random 3-state"],
                random=random_check(seed),
                family=[exact(n) for n in [*range(1, 15), 64, 256]],
                method="Exact rational DAG. Enumerate n<=14. At n=64,256 check every layer hull and both fork extrema. Distinctness follows by modular decoding.",
                late_gate="Aligned exits MN, M-only 0, old blank -X, six-A -X/4, six-B and B1/B2 0. One local exit bit.",
                diagnostic="Y=1{sixA,C=-X}, three A categories equiprobable. E[Y]=(1-p)^n/60 and E[YF]=(1-p)^n/240.",
                scope="Deterministic exact prefix K reconstruction only. No lower bound for randomized endpoints or direct common-gate algorithms.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the numerical checks")
    report = json.dumps(run(), indent=2, allow_nan=False)
    Path(__file__).with_suffix(".json").write_text(report + "\n", encoding="utf-8")
    print(report)
