"""Full-history LP and an independent check of the pre-sampled sign policy.

Run with python verify.py. Each environment fixes one binary response kernel
per time, independent of prior history given the current action. Both the LP
constraints and the requested expectations are separately affine in each
kernel, so all four deterministic maps at each time suffice.
"""

import json
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, isqrt, lcm, prod
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def exact_dual_bound(matrix, dual):
    """Reconstruct then check the minimization dual using exact arithmetic."""
    weights = [Fraction(float(x)).limit_denominator(10**6) for x in dual]
    lhs = [Fraction(0)] * matrix.shape[1]
    for row, weight in enumerate(weights):
        if weight:
            for k in range(matrix.indptr[row], matrix.indptr[row + 1]):
                lhs[matrix.indices[k]] += weight * int(matrix.data[k])
    # A^T w <= (-1, 0, ..., 0). Only the two fair initial arms have nonzero RHS.
    if lhs[0] > -1 or max(lhs[1:]) > 0:
        raise ArithmeticError("Could not recover an exact dual certificate")
    return -(weights[0] + weights[1]) / 2


def solve_full_tree(d):
    """Use one realization weight per alternating history ending in an action."""
    # Column zero holds alpha. Each level encodes a1 y1 a2 ... yi a(i+1)
    # from left to right as bits (-1 -> 0, +1 -> 1).
    offsets = [1]
    for i in range(d + 1):
        offsets.append(offsets[-1] + 2 * 4**i)
    n = offsets[-1]
    rows, cols, coeff, rhs = [], [], [], []

    def equation(terms, value=0):
        for col, weight in terms:
            if weight:
                rows.append(len(rhs))
                cols.append(col)
                coeff.append(weight)
        rhs.append(value)

    for a in (0, 1):
        equation([(offsets[0] + a, 1)], 0.5)
    for i in range(1, d + 1):
        # At each possible observation, both next-action weights sum to
        # the parent. Their ratios to a positive parent recover a policy.
        for p in range(2 * 4**(i - 1)):
            for y in (0, 1):
                child = offsets[i] + 4 * p + 2 * y
                equation([(child, 1), (child + 1, 1), (offsets[i - 1] + p, -1)])

        # A map (y_minus, y_plus) has gain y_plus - y_minus in bit encoding.
        # Use all 4**i distinct environment prefixes at this depth.
        for maps in product(tuple(product((0, 1), repeat=2)), repeat=i):
            paths = [0, 1]
            for mapping in maps:
                paths = [4 * p + 2 * mapping[p % 2] + a for p in paths for a in (0, 1)]
            gain = prod(yp - ym for ym, yp in maps)
            equation([(offsets[i] + p, 2 * (p % 2) - 1) for p in paths] + [(0, -gain)])

    matrix = coo_matrix((coeff, (rows, cols)), shape=(len(rhs), n)).tocsr()
    cost = np.zeros(n)
    cost[0] = -1
    res = linprog(cost, A_eq=matrix, b_eq=rhs, bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    dual = res.eqlin.marginals
    return {
        "variables": n,
        "equalities": len(rhs),
        "vertex_equalities": sum(4**i for i in range(1, d + 1)),
        "alpha": float(res.x[0]),
        "alpha_dual": float(-np.dot(rhs, dual)),
        "exact_dual_bound": str(exact_dual_bound(matrix, dual)),
        "max_eq_residual": float(np.max(np.abs(matrix @ res.x - rhs))),
        "max_nonneg_violation": max(0.0, float(-res.x.min())),
        "max_dual_violation": max(0.0, float((matrix.T @ dual - cost).max())),
    }


def sign_law(d):
    lower = isqrt(d)
    lower -= (d - lower) % 2
    upper = lower + 2
    alpha = Fraction(d + lower * upper, d * (lower + upper))
    p = Fraction(d - lower**2, upper**2 - lower**2)
    masses = {lower: 1 - p, upper: p}
    law = {}
    for u in product((-1, 1), repeat=d):
        t = sum(u)
        if masses.get(t):
            law[u] = masses[t] / comb(d, (d + t) // 2)
    assert sum(law.values()) == 1
    assert sum(w * sum(u)**2 for u, w in law.items()) == d
    for i in range(d):
        assert sum(w * u[i] for u, w in law.items()) == alpha
        for j in range(i):
            assert sum(w * u[j] * u[i] for u, w in law.items()) == 0
    return alpha, law, {str(t): str(w) for t, w in masses.items() if w}


def check_vertices(d, law, alpha):
    """Enumerate the actual policy paths with integer multiplicities."""
    denominator = lcm(*(w.denominator for w in law.values()))
    checks = Counter()
    for env in product(((1, 0), (-1, 0), (0, 1), (0, -1)), repeat=d):
        totals = [0] * d
        for u, weight in law.items():
            count = int(weight * denominator)
            for a1 in (-1, 1):
                a = a1
                for i, (b, g) in enumerate(env):
                    y = b + g * a
                    state = (a1 if i == 0 else u[i - 1]) * y
                    a = state * u[i]
                    totals[i] += a * count
        gain = 1
        for i, (_, g) in enumerate(env):
            gain *= g
            assert Fraction(totals[i], 2 * denominator) == alpha * gain
            checks[i] += 1
    return [checks[i] for i in range(d)]


def check_continuous(d, law, alpha, rng, n):
    """Random kernels, with exact path enumeration rather than sampled outcomes."""
    # Draw the means for actions -1 and +1 independently from [-1, 1].
    means = rng.uniform(-1, 1, size=(n, d, 2))
    b = means.mean(axis=2)
    g = (means[:, :, 1] - means[:, :, 0]) / 2
    expected = np.zeros((n, d))
    for u, weight in law.items():
        for a1 in (-1, 1):
            paths = [(a1, float(weight) / 2)]
            for i in range(d):
                children = []
                for a, mass in paths:
                    mean = b[:, i] + g[:, i] * a
                    for y in (-1, 1):
                        prob = mass * (1 + y * mean) / 2
                        next_a = (a1 if i == 0 else u[i - 1]) * y * u[i]
                        expected[:, i] += prob * next_a
                        children.append((next_a, prob))
                paths = children
    target = float(alpha) * np.cumprod(g, axis=1)
    return np.max(np.abs(expected - target), axis=0).tolist()


def main():
    seed, samples = 20261224, 512
    rng = np.random.default_rng(seed)
    results = []
    for d in range(1, 6):
        lp = solve_full_tree(d)
        alpha, law, masses = sign_law(d)
        assert lp["exact_dual_bound"] == str(alpha)
        assert abs(lp["alpha"] - float(alpha)) < 1e-8
        checked = check_vertices(d, law, alpha)
        errors = check_continuous(d, law, alpha, rng, samples)
        assert checked == [4**d] * d and max(errors) < 1e-12
        results.append({
            "d": d,
            "predicted_alpha": str(alpha),
            "full_history_lp": lp,
            "sign_policy": {
                "T_probabilities": masses,
                "support_size": len(law),
                "exact_vertex_checks_passed_per_step": checked,
                "continuous_max_abs_error_per_step": errors,
            },
        })
    report = {
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "seed": seed,
        "random_kernels_per_d": samples,
        "results": results,
    }
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
