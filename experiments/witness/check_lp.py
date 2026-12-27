"""Enumerate compatible clue laws and solve the robust guessing LP and its dual."""

import json
from fractions import Fraction
from itertools import combinations, product


PATHS = tuple(p for p in product((1, -1, 0), repeat=2) if p != (0, 0))
WIDTHS = ("0", "1/48", "1/24", "1/16", "1/12", "1/8")


def _vertices(label, np):
    # Use counts out of 12. Remove the last column sum, implied by the row sums.
    equations = [(axis, value) for axis in (0, 1) for value in (label, -label, 0)]
    matrix = np.array([[int(p[a] == v) for p in PATHS] for a, v in equations])
    rhs = np.array([7, 1, 4] * 2)
    vertices = set()
    for basis in combinations(range(len(PATHS)), len(rhs) - 1):
        block = matrix[:-1, basis]
        if np.linalg.matrix_rank(block) < len(basis):
            continue
        counts = np.zeros(len(PATHS), dtype=int)
        solution = np.linalg.solve(block, rhs[:-1])
        # Every nonsingular transportation basis is unimodular.
        if not np.allclose(solution, np.rint(solution), rtol=0, atol=1e-9):
            raise ArithmeticError("Unexpected nonintegral basis solution")
        counts[list(basis)] = np.rint(solution).astype(int)
        if np.all(counts >= 0) and np.array_equal(matrix @ counts, rhs):
            vertices.add(tuple(counts.tolist()))
    return np.array(sorted(vertices))


def run():
    """Return JSON-compatible optima, policies and independently solved dual bounds."""
    import numpy as np
    from scipy.optimize import linprog

    plus, minus = (_vertices(label, np) for label in (1, -1))
    # Accuracy minus 1/2 in world i is d[i] @ g, since the labels are equiprobable.
    d = np.array([p - m for p, m in product(plus, minus)]) / 24
    n, k = d.shape
    pairs = np.array([d[i] - d[j] for i in range(n) for j in range(n) if i != j])
    # Free variables (g, t). Put the box constraints into A so the dual is explicit.
    a = np.vstack((np.column_stack((-d, np.ones(n))),
                   np.column_stack((pairs, np.zeros(len(pairs)))),
                   np.column_stack((np.eye(k), np.zeros(k))),
                   np.column_stack((-np.eye(k), np.zeros(k)))))
    c = np.r_[np.zeros(k), 1.0]
    results = []
    for width in WIDTHS:
        w = float(Fraction(width))
        b = np.r_[np.zeros(n), np.full(len(pairs), w), np.ones(k), np.zeros(k)]
        primal = linprog(-c, A_ub=a, b_ub=b, bounds=(None, None), method="highs")
        dual = linprog(b, A_eq=a.T, b_eq=c, bounds=(0, None), method="highs")
        if not primal.success or not dual.success:
            raise RuntimeError((primal.message, dual.message))
        g = np.clip(primal.x[:k], 0, 1)
        gains = d @ g
        low, high = float(gains.min()), float(gains.max())
        upper = float(dual.fun)
        residual = max(float(np.max(a @ primal.x - b)),
                       float(np.max(np.abs(a.T @ dual.x - c))),
                       float(-dual.x.min()), abs(low + primal.fun),
                       high - low - w, abs(upper - low))
        if residual > 1e-9:
            raise ArithmeticError(f"LP check failed at w={width}: {residual}")
        results.append(dict(w=width, worst_gain=low, worst_accuracy=0.5 + low,
                            accuracy_range=high - low, dual_upper_gain=upper,
                            max_residual=residual, guess_plus=g.tolist()))
    return dict(paths=[list(p) for p in PATHS], missing=0,
                vertex_counts=[len(plus), len(minus)], world_count=n, results=results)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
