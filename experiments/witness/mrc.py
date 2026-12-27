"""An independent moment-constrained minimax classifier on the same receipts.

The ambiguity set and estimator are exactly matched; path enumeration is
intentionally exponential. scipy is needed for this small LP baseline.
"""

from .flow import compile_rule
from .frontier import paths, population


def solve(flow, routes):
    """Maximize Bayes error over completions via the path-law LP."""
    import numpy as np
    from scipy.optimize import linprog

    # Per vote b, A @ q_b = F_b. Overlap h[p] <= both masses on path p.
    table = np.array([[float(e in p) for p in routes] for e in flow])
    rhs = np.asarray(list(flow.values()), dtype=float).T.reshape(-1)
    n = len(routes)
    eye = np.eye(n)
    blank = np.zeros_like(eye)
    zeros = np.zeros_like(table)
    solution = linprog(np.r_[np.zeros(2*n), -np.ones(n)],
                       A_eq=np.block([[table, zeros, zeros], [zeros, table, zeros]]),
                       b_eq=rhs,
                       A_ub=np.block([[-eye, blank, eye], [blank, -eye, eye]]),
                       b_ub=np.zeros(2*n), bounds=(0, None), method="highs")
    if not solution.success:
        raise ArithmeticError(solution.message)
    return -float(solution.fun)


def run():
    results = []
    for n in (2, 3, 4, 5):
        flow = population(n)
        routes = [p for word, p in paths(n)]
        reference = solve(flow, routes)
        rule = compile_rule(flow)
        error = abs(reference - float(rule.bound))
        if error > 1e-9:
            raise ArithmeticError("moment LP and cut disagree")
        results.append(dict(cues=n, paths=len(routes), transitions=len(flow),
                            mrc_error=reference, cut_error=float(rule.bound), gap=error))
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))
