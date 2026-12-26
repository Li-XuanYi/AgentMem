"""Check per-history projections of the full set of legal couplings.

Run with python -B refine-logs/coevolution/envelope.py. At execution time a
trajectory carries just its current interval. Here every history is unfolded
for comparison with two independent LP optimizations per coordinate.
"""
import json
from pathlib import Path

import numpy as np

from intervals import (EPS, U, V, Node, backward, extrema, lp, random_graph,
                       unfold, validate, weighted)


def project(node, incoming, table):
    """Propagate the feasible interval, keeping parallel actions distinct."""
    if node.kind != "read":
        return [incoming] * len(node.edges)
    a, b = incoming
    low_sum, high_sum = weighted(node.edges, table)
    projected = []
    for j, p in node.edges:
        lo, hi = table[j]
        left = max(lo, (a - (high_sum - p * hi)) / p)
        right = min(hi, (b - (low_sum - p * lo)) / p)
        assert left <= right + EPS
        projected.append((left, right) if left <= right else ((left + right) / 2,) * 2)
    return projected


def envelope(graph):
    validate(graph)
    table = backward(graph)
    if table[0] is None or table[0][0] > EPS or table[0][1] < -EPS:
        return None
    tree, origin = unfold(graph)
    bounds = np.zeros((len(tree), 2))
    for i, node in enumerate(tree):
        children = project(graph[origin[i]], bounds[i], table)
        for (j, _), interval in zip(node.edges, children):
            bounds[j] = interval
    return tree, bounds


def attenuation(bounds):
    """Common signed coefficient with maximum absolute value for each history.

    For a fixed K=k attainable at this history, the allowed coefficients are
    exactly the segment from 0 to k. Their intersection is fixed by the two
    attainable endpoints. No coupling needs to realize all endpoints at once.
    """
    lo, hi = bounds.T
    return np.clip(0., lo, hi)


def check(result, errors):
    tree, bounds = result
    oracle = np.array([extrema(tree, e) for e in np.eye(len(tree))])
    g = attenuation(bounds)

    def close(key, value):
        gap = float(np.max(np.abs(value)))
        assert gap < 1e-9, (key, gap)
        errors[key] = max(errors.get(key, 0.), gap)

    close("endpoint_vs_lp", bounds - oracle)
    common_min = np.max(np.minimum(0., oracle), axis=1)
    common_max = np.min(np.maximum(0., oracle), axis=1)
    close("max_common_strength", np.abs(g) - np.maximum(-common_min, common_max))
    for t in (0., .25, .5, .75, 1.):
        # Each row is a separate coordinate check, not a joint witness.
        k = (1-t) * oracle[:, 0] + t * oracle[:, 1]
        alpha = np.divide(g, k, out=np.zeros_like(g), where=np.abs(k) > EPS)
        close("alpha_violation", alpha - np.clip(alpha, 0, 1))
        close("attenuation", alpha*k - g)
        # Freeze the chosen K. First label u tilts the old path by 1+uK.
        # A fresh independent label v tilts the late fair read C by 1+v alpha C.
        for c in (-1, 1):
            density = (1 + k[:, None]*U) * (1 + c*alpha[:, None]*V)
            close("negative_joint_density", np.minimum(0., density))
            for sign in (-1, 1):
                mixture = density[:, U*V == sign].mean(axis=1)
                close("late_read_density", mixture - (1 + sign*g*c))
    return g


def six_actions():
    """After observing X, select aligned +/-, M-only +/-, blank A or blank B."""
    weights = (.15, .15, .05, .05, .4, .2)
    plus = tuple(zip((3, 4, 7, 8, 9, 10), weights))
    minus = tuple(zip((5, 6, 7, 8, 9, 10), weights))
    return [Node(0, 0, "obs", ((1, .5), (2, .5))),
            Node(0, 0, "read", plus), Node(0, 0, "read", minus),
            Node(1, 1), Node(-1, -1), Node(1, -1), Node(-1, 1),
            Node(1, 0), Node(-1, 0), Node(0, 0), Node(0, 0)]


def example(errors):
    graph = six_actions()
    tree, bounds = envelope(graph)
    assert lp(graph) is None
    g = check((tree, bounds), errors)
    expected = np.array([[1, 1], [1, 1], [0, 0], [0, 0], [-1, -.25], [-1, .5]])
    assert np.max(np.abs(bounds[3:9] - expected)) < EPS
    assert np.max(np.abs(bounds[9:] + expected[:, ::-1])) < EPS
    assert np.max(np.abs(g[3:9] - [1, 1, 0, 0, -.25, 0])) < EPS
    assert np.max(np.abs(g[3:9] + g[9:])) < EPS

    weights = np.array([p for _, p in tree[1].edges])
    product = np.array([s.m*s.n for s in tree[3:9]])
    centered = product - weights @ product
    table = backward(graph)
    local = np.array([table[j] for j, _ in graph[1].edges])
    clipped = np.clip(centered, *local.T)
    equal_blanks = np.array([1, 1, 0, 0, -.5, -.5])
    assert abs(weights @ equal_blanks) < EPS
    assert np.all(equal_blanks >= local[:, 0]) and np.all(equal_blanks <= local[:, 1])
    assert expected[5, 0] < 0 < expected[5, 1]
    assert abs(weights @ g[3:9] - .2) < EPS
    assert abs(weights @ product - .3) < EPS
    assert abs(weights @ centered) < EPS and abs(min(centered - clipped) + .3) < EPS
    assert abs(weights @ clipped - .12) < EPS

    # Reward only blank A with C=-X. Integrate over all 24 terminal paths.
    moment = np.zeros(4)
    means = np.zeros(2)
    for x, offset in [(1, 3), (-1, 9)]:
        for action, p in enumerate(weights):
            i = offset + action
            for c in (-1, 1):
                y = float(action == 4 and c == -x)
                f = g[i]*c
                moment += .25*p*y*np.array([1, c, tree[i].m*tree[i].n*c, f])
                means += .25*p*y*np.array([1+f, 1-f])
    assert np.max(np.abs(moment - [.2, 0, 0, .05])) < EPS
    assert np.max(np.abs(means - [.25, .15])) < EPS
    return dict(action_order=["aligned+", "aligned-", "M+", "M-", "A", "B"],
                weights=weights.tolist(), shared_node_feasible=False,
                intervals_X_plus=bounds[3:9].tolist(), intervals_X_minus=bounds[9:].tolist(),
                g_X_plus=g[3:9].tolist(), g_X_minus=g[9:].tolist(),
                X_plus=dict(g_drift=weights @ g[3:9], product_drift=weights @ product,
                            centered_max_bound_violation=np.max(np.abs(centered-clipped)),
                            centered_then_clipped_drift=weights @ clipped,
                            equal_blank_witness=equal_blanks.tolist()),
                reward="1{action=A,C=-X}", E_Y=moment[0], credit_C=moment[1],
                credit_MNC=moment[2], credit_F=moment[3], means_F_plus_minus=means.tolist())


def run(seed=20261226):
    rng = np.random.default_rng(seed)
    errors = {}
    fixed = example(errors)
    # Regression: two distinct actions with the very same target. The second
    # edge must still enter the sibling sum for the first (and vice versa).
    parallel = [Node(0, 0, "read", ((1, .75), (1, .25))), Node(0, 0)]
    tree, bounds = envelope(parallel)
    assert np.max(np.abs(bounds[1:] - [[-1/3, 1/3], [-1, 1]])) < EPS
    check((tree, bounds), errors)
    parallel_ranges = bounds[1:].tolist()
    random = []
    for depth, quota in [(2, 16), (3, 4)]:
        tried = accepted = histories = nonpoint = same_sign = 0
        while accepted < quota and tried < 10000:
            tried += 1
            result = envelope(random_graph(rng, depth))
            if result is None:
                continue
            g = check(result, errors)
            tree, bounds = result
            wide = bounds[:, 1] - bounds[:, 0] > EPS
            accepted += 1
            histories += len(tree)
            nonpoint += int(np.sum(wide))
            same_sign += int(np.sum(wide & (np.abs(g) > EPS)))
        assert accepted == quota
        random.append(dict(read_depth=depth, attempted=tried, feasible_checked=accepted,
                           histories=histories, lp_endpoints=2*histories,
                           nonpoint=nonpoint, nonpoint_strict_same_sign=same_sign))
    return dict(seed=seed, six_actions=fixed, parallel_action_ranges=parallel_ranges,
                random=random, max_abs_error=errors)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the numerical checks")
    report = json.dumps(run(), indent=2, allow_nan=False)
    Path(__file__).with_suffix(".json").write_text(report + "\n", encoding="utf-8")
    print(report)
