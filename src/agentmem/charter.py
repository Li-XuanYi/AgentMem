"""Protect a class of still-unknown edits to one signed credit table.

An early tool exposes a pair (i,j). Two later observations expose i then j.
Only a single sign is kept. The target table is supplied after the first
update, possibly by a different task. See experiments/recode/METHOD.md.
"""
from dataclasses import dataclass

from .recode import Plan


def _table(goal, delta):
    import numpy as np
    a = np.asarray(goal, dtype=float)
    if (a.ndim != 2 or not a.size or not 0 < delta <= 1 or not np.isfinite(a).all()
            or np.min(abs(a)) < delta-1e-12 or np.max(abs(a)) > 1+1e-12
            or np.min(abs(a)) <= 0):
        raise ValueError("invalid table or floor")
    return a


@dataclass(frozen=True)
class Charter:
    early: dict
    shape: tuple
    floor: float
    guarantee: float

    def begin(self, bit, pair, coin):
        """Overwrite the bit and discard the pair. No query is available."""
        if bit not in (-1, 1) or not 0 <= coin < 1:
            raise ValueError("invalid bit or coin")
        return bit if coin < (1+self.early[pair])/2 else -bit

    def finish(self, goal):
        """Return the best continuation or a four-cell obstruction.

        Use steps 1 and 2 of the returned Plan with q=0, and divide the
        final vote by its gain. The early slopes are unchanged.
        """
        import numpy as np
        g = _table(goal, self.floor)
        if g.shape != self.shape:
            raise ValueError("support changed")
        r = np.array([g[p] / self.early[p] for p in np.ndindex(g.shape)]).reshape(g.shape)
        ref = np.outer(r[:, 0], r[0, :]/r[0, 0])
        hits = np.argwhere(~np.isclose(r, ref, atol=0., rtol=1e-7))
        if len(hits):
            i, j = map(int, hits[0])
            return Plan(1, 3, 0., {}, ((0, 0), (i, 0), (0, j), (i, j)), "interaction")
        i, j = np.unravel_index(abs(r).argmax(), r.shape)
        gain = min(1., 1./abs(r[i, j]))
        table = {(0, p, None): s for p, s in self.early.items()}
        table.update({(1, k, 0): float(x) for k, x in enumerate(r[:, j]*gain)})
        table.update({(2, k, 0): float(x) for k, x in enumerate(r[i, :]/r[i, j])})
        return Plan(1, 3, float(gain), table)


def protect(seed, delta):
    """Optimize against every compatible future target, with no target list."""
    import numpy as np
    from scipy.optimize import linprog
    g = _table(seed, delta)
    m, n = g.shape
    h = -np.log(abs(g)).ravel()
    length = -np.log(delta)
    # The compatible log tables are h + B u in the box [0,L].
    b = np.zeros((m*n, m+n))
    for k, (i, j) in enumerate(np.ndindex(g.shape)):
        b[k, i] = b[k, m+j] = 1.
    rows = np.vstack((b, -b))

    def minimize(c, a, rhs, bounds):
        lp = linprog(c, A_ub=a, b_ub=rhs, bounds=bounds, method="highs")
        if not lp.success:
            raise ArithmeticError(lp.message)
        return lp

    # A simultaneous lower-envelope constraint per cell suffices, even
    # though no single target necessarily attains the entire lower envelope.
    free = [(None, None)]*(m+n)
    limits = np.r_[length-h, h]
    low = h + np.array([minimize(row, rows, limits, free).fun for row in b])
    aug = np.column_stack((rows, np.r_[-np.ones(m*n), np.zeros(m*n)]))
    result = minimize(np.r_[np.zeros(m+n), 1.], aug, np.r_[low-h, h],
                      free+[(0., None)])
    x = np.maximum(0., h + b @ result.x[:-1])
    early = {p: float(np.sign(g[p])*np.exp(-x[k])) for k, p in enumerate(np.ndindex(g.shape))}
    return Charter(early, g.shape, delta, float(np.exp(-result.fun)))
