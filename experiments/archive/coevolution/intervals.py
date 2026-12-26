"""Finite DAG feasibility and exact path checks. Run with Python, NumPy and SciPy.

Nodes are indexed in topological order, root first. Each outgoing edge is a
distinguishable event or action, even when two edges have the same target.
Observation probabilities are used only for evaluating the example policies.
Only backward() and advance() belong to the compiler. The exponential tree
and its independent LP are small-instance oracles, never runtime state.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


class Node(NamedTuple):
    m: float
    n: float
    kind: str = "end"
    edges: tuple = ()  # pairs (target index, probability)


EPS = 1e-12
ARMS = np.array([(1, 1), (1, -1), (-1, 1), (-1, -1)])
U, V = ARMS.T
W = np.column_stack((np.ones(4), U, V, U * V))


def validate(g):
    """Check the supplied complete finite model, not its external validity."""
    assert g[0].m == g[0].n == 0
    reached = {0}
    for i, (m, n, kind, edges) in enumerate(g):
        assert i in reached and abs(m) <= 1 and abs(n) <= 1
        if kind == "end":
            assert not edges
            continue
        assert kind in ("obs", "read") and edges
        assert all(i < j < len(g) and p > 0 for j, p in edges)
        assert abs(sum(p for j, p in edges) - 1) < EPS
        reached.update(j for j, p in edges)
        for d in (0, 1):
            if kind == "obs":
                assert all(g[j][d] == g[i][d] for j, p in edges)
            else:
                assert abs(sum(p * g[j][d] for j, p in edges) - g[i][d]) < EPS


def weighted(edges, intervals):
    return tuple(sum(p * intervals[j][d] for j, p in edges) for d in (0, 1))


def backward(g):
    """All attainable incoming K values per node, before pinning root K=0."""
    intervals = [None] * len(g)
    for i in reversed(range(len(g))):
        m, n, kind, edges = g[i]
        if any(intervals[j] is None for j, p in edges):
            continue
        lo, hi = abs(m + n) - 1, 1 - abs(m - n)
        if kind == "obs":
            for j, p in edges:
                a, b = intervals[j]
                lo, hi = max(lo, a), min(hi, b)
        elif kind == "read":
            a, b = weighted(edges, intervals)
            lo, hi = max(lo, a), min(hi, b)
        if lo <= hi + EPS:
            intervals[i] = (lo, hi) if lo <= hi else ((lo + hi) / 2,) * 2
    return intervals


def advance(node, k, intervals):
    """Child values depend on just the current node, its K and the static table."""
    if node.kind != "read":
        return [k] * len(node.edges)
    a, b = weighted(node.edges, intervals)
    assert a - EPS <= k <= b + EPS
    t = 0.0 if b == a else min(1.0, max(0.0, (k - a) / (b - a)))
    values = []
    for j, _ in node.edges:
        lo, hi = intervals[j]
        values.append(lo + t * (hi - lo))
    return values


def unfold(g):
    origin, tree = [0], []
    while len(tree) < len(origin):
        node = g[origin[len(tree)]]
        edges = []
        for j, p in node.edges:
            edges.append((len(origin), p))
            origin.append(j)
        tree.append(node._replace(edges=tuple(edges)))
    return tree, origin


def lp(g, objective=None, pin=True):
    """One K per supplied node. Encode four nonnegative densities directly."""
    rows, cols, data = [], [], []

    def row(items):
        r = rows[-1] + 1 if rows else 0
        for j, x in items:
            rows.append(r)
            cols.append(j)
            data.append(x)

    if pin:
        row([(0, 1)])
    for i, node in enumerate(g):
        if node.kind == "obs":
            for j, p in node.edges:
                row([(i, 1), (j, -1)])
        elif node.kind == "read":
            row([(i, 1)] + [(j, -p) for j, p in node.edges])
    count = rows[-1] + 1 if rows else 0
    eq = coo_matrix((data, (rows, cols)), shape=(count, len(g)))
    m, n = np.array([node[:2] for node in g]).T
    idx = np.arange(4 * len(g))
    ub = coo_matrix((np.tile(-U * V, len(g)), (idx, idx // 4)))
    rhs = 1 + m[:, None] * U + n[:, None] * V
    result = linprog(np.zeros(len(g)) if objective is None else objective,
                     A_ub=ub, b_ub=rhs.ravel(), A_eq=eq, b_eq=np.zeros(count),
                     bounds=(None, None), method="highs")
    assert result.status in (0, 2), result.message
    return float(result.fun) if result.success else None


def extrema(g, objective, pin=True):
    lo = lp(g, objective, pin)
    return None if lo is None else (lo, -lp(g, -objective, pin))


def verify(g, intervals, tree, origin, y, errors):
    """Roll out four policies on every prefix and compare to path identities."""
    def check(name, difference):
        gap = float(np.max(np.abs(difference)))
        assert gap < 1e-9, (name, gap)
        errors[name] = max(errors[name], gap)

    k, base = np.zeros(len(tree)), np.zeros(len(tree))
    mass = np.zeros((len(tree), 4))
    base[0], mass[0] = 1, 1
    means, credit, total = np.zeros(4), np.zeros(4), np.zeros(4)
    for i, node in enumerate(tree):
        lo, hi = intervals[origin[i]]
        check("interval", max(lo - k[i], k[i] - hi, 0))
        z = np.array([1, node.m, node.n, k[i]])
        density = W @ z
        check("negative_density", np.minimum(0, density))
        check("prefix_likelihood", mass[i] - base[i] * density)
        check("prefix_mixture", mass[i].mean() - base[i])
        for sign in (-1, 1):
            for label, col, value in zip(("M", "N", "K"), (U, V, U * V), z[1:]):
                check("prefix_" + label,
                      mass[i, col == sign].mean() - base[i] * (1 + sign * value))
        if node.kind == "end":
            means += mass[i] * y[i]
            credit += base[i] * y[i] * z
            total += mass[i]
            continue
        child_k = advance(g[origin[i]], k[i], intervals)
        row_sum = np.zeros(4)
        expectation = 0.
        for (j, p), value in zip(node.edges, child_k):
            k[j], base[j] = value, base[i] * p
            expectation += p * value
            q = np.full(4, p, dtype=float)
            if node.kind == "obs":
                check("observation_change", value - k[i])
            else:
                after = W @ [1, tree[j].m, tree[j].n, value]
                # At zero density the arm never visits this prefix. Use pi there.
                active = density > EPS
                q[active] *= np.maximum(0., after[active]) / density[active]
            mass[j] = mass[i] * q
            row_sum += q
        check("K_martingale", expectation - k[i])
        check("policy_row", row_sum - 1)
    check("terminal_mass", total - 1)
    check("credit", means @ W / 4 - credit)
    return k, means, credit


def witness(p):
    """X=+1,-1. Read +1,-1,0. Both zero actions merge at node 7.

    M=a and N=Xa force K=X for a=+1,-1. At a=0 the martingale
    condition gives K=-pX/(1-p), admissible exactly when p<=1/2.
    The product MN instead has conditional mean pX, breaking normalization.
    """
    return [Node(0, 0, "obs", ((1, .5), (2, .5))),
            Node(0, 0, "read", ((3, p/2), (4, p/2), (7, 1-p))),
            Node(0, 0, "read", ((5, p/2), (6, p/2), (7, 1-p))),
            Node(1, 1), Node(-1, -1), Node(1, -1), Node(-1, 1), Node(0, 0)]


def random_graph(rng, depth):
    """Recombine equal (M,N) after each read. Every observation has two outcomes."""
    g = [Node(0, 0)]
    layer = {(0, 0): 0}
    for _ in range(depth):
        start = len(g)
        for (m, n), i in layer.items():
            q = float(rng.uniform(.1, .9))
            g[i] = Node(m, n, "obs", ((len(g), q), (len(g)+1, 1-q)))
            g.extend([Node(m, n), Node(m, n)])
        layer = {}
        for i in range(start, len(g)):
            m, n = g[i][:2]
            dm = float(rng.choice([.5, 1, 1])) * (1 - abs(m))
            dn = float(rng.choice([-1, -.5, 0, .5, 1])) * (1 - abs(n))
            p = float(rng.choice([.25, .5, .75, 1]))
            q = float(rng.choice([1/3, .5, .5, 2/3]))
            scale = max(q, 1-q)
            edges = []
            for step, weight in [((1-q)/scale, p*q), (-q/scale, p*(1-q)), (0, 1-p)]:
                if weight == 0:
                    continue
                key = (m + step*dm, n + step*dn)
                if key not in layer:
                    layer[key] = len(g)
                    g.append(Node(*key))
                edges.append((layer[key], weight))
            g[i] = Node(m, n, "read", tuple(edges))
    return g


def run(seed=20261225, trials=300):
    rng = np.random.default_rng(seed)
    errors = defaultdict(float)

    def compare(g, y=None):
        validate(g)
        intervals = backward(g)
        tree, origin = unfold(g)
        root = intervals[0]
        possible = root is not None and root[0] <= EPS and root[1] >= -EPS
        tree_ok, dag_ok = lp(tree) is not None, lp(g) is not None
        assert possible == tree_ok and (not dag_ok or possible)
        obj = np.zeros(len(tree))
        obj[0] = 1.
        free = extrema(tree, obj, pin=False)
        assert (root is None) == (free is None)
        if free is not None:
            gap = max(abs(a-b) for a, b in zip(root, free))
            assert gap < 1e-9
            errors["root_endpoints_vs_tree_LP"] = max(errors["root_endpoints_vs_tree_LP"], gap)
        info = dict(root_interval=root, feasible=possible, tree_lp=tree_ok, dag_lp=dag_ok)
        if possible:
            if y is None:
                y = rng.random(len(tree))
            result = verify(g, intervals, tree, origin, y, errors)
        else:
            result = None
        return info, result, tree, origin

    examples = []
    for p in (.25, .5, .75):
        # Breadth-first terminal order is (+,+), (+,-), (+,0), (-,+), (-,-), (-,0).
        y = np.zeros(9)
        y[5] = 1.
        info, result, tree, _ = compare(witness(p), y)
        assert info["feasible"] == (p <= .5) and not info["dag_lp"]
        product = np.array([node.m*node.n for node in tree])
        drift = [sum(w * product[j] for j, w in tree[i].edges) - product[i] for i in (1, 2)]
        assert drift == [p, -p] and product[5] == 0.
        info.update(p=p, required_K_zero=[-p/(1-p), p/(1-p)],
                    product_read_drift=drift, product_credit=0.)
        if result is not None:
            k, means, credit = result
            expected = [0, 0, 0, 1, 1, -p/(1-p), -1, -1, p/(1-p)]
            limits = np.array([extrema(tree, e) for e in np.eye(len(tree))])
            assert np.max(np.abs(limits - k[:, None])) < EPS
            assert np.max(np.abs(k - expected)) < EPS
            assert np.max(np.abs(means - (1-p-U*V*p)/2)) < EPS
            assert np.max(np.abs(credit - [(1-p)/2, 0, 0, -p/2])) < EPS
            info.update(unique=True, K_terminal=k[3:].tolist(),
                        arm_means=means.tolist(), credits=credit.tolist())
        examples.append(info)

    # Every child interval is a singleton. This exercises zero-width allocation.
    fixed = [Node(0, 0, "read", ((1, .5), (2, .5))),
             Node(1, 0, "read", ((3, .5), (4, .5))),
             Node(-1, 0, "read", ((5, .5), (6, .5))),
             Node(1, 1), Node(1, -1), Node(-1, 1), Node(-1, -1)]
    zero, result, _, _ = compare(fixed, [0, 0, 0, 1, 0, 0, 1])
    assert zero["dag_lp"] and np.array_equal(result[0][3:], [1, -1, -1, 1])

    # Feasibility says nothing about extremal credit over all possible witnesses.
    free_g = [Node(0, 0, "read", ((1, .5), (1, .5))), Node(0, 0)]
    ambiguity, result, tree, _ = compare(free_g, [0, 1, 0])
    bounds = extrema(tree, np.array([0, .5, 0]))
    assert bounds == (-.5, .5) and result[2][-1] == 0
    ambiguity.update(tree_credit_range=bounds, selected_credit=float(result[2][-1]))

    counts = dict(both=0, tree_only=0, neither=0, merged=0,
                  feasible_with_distinct_K_at_merge=0, max_dag_nodes=0, max_tree_nodes=0)
    for t in range(trials):
        g = random_graph(rng, 2 + t % 2)
        info, result, tree, origin = compare(g)
        counts["both" if info["dag_lp"] else "tree_only" if result else "neither"] += 1
        counts["merged"] += int(len(tree) > len(g))
        counts["max_dag_nodes"] = max(counts["max_dag_nodes"], len(g))
        counts["max_tree_nodes"] = max(counts["max_tree_nodes"], len(tree))
        if result:
            seen = defaultdict(list)
            for i, value in zip(origin, result[0]):
                seen[i].append(value)
            counts["feasible_with_distinct_K_at_merge"] += int(
                any(max(values) - min(values) > EPS for values in seen.values()))
    return dict(numpy=np.__version__, scipy=scipy.__version__, seed=seed,
                arm_order=["++", "+-", "-+", "--"], credit_order=["E[Y]", "M", "N", "K"],
                example_terminal_order=["++", "+-", "+0", "-+", "--", "-0"],
                reward="1{X=+1,a=0} for the three p examples", examples=examples,
                zero_width=zero, ambiguity=ambiguity,
                random=dict(trials=trials, read_depths=[2, 3], **counts),
                max_abs_error=dict(errors))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the numerical checks")
    report = json.dumps(run(), indent=2, allow_nan=False)
    Path(__file__).with_suffix(".json").write_text(report + "\n", encoding="utf-8")
    print(report)
