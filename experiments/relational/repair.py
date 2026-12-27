"""Recover directional contrasts on old jobs using only original-pair scalar queries.

The bound assumes H = X J X.T, J.T = -J, J.T J = I in ambient dimension
2m, G = X X.T supplied. The full operator is not generally identifiable.
"""

from math import comb
import numpy as np


def bound(r, m):
    if not 0 <= r <= 2*m:
        raise ValueError("rank exceeds the declared ambient dimension")
    return comb(r, 2) - 2*comb(max(0, r-m), 2)


def certify(g, h, m, tol=1e-7):
    """Existence of a complex Gram lift. This is NOT evidence of model validity."""
    z = g + 1j*h
    if not np.all(np.isfinite(z)) or not np.allclose(z, z.T.conj(), atol=tol, rtol=0):
        return False
    eig = np.linalg.eigvalsh(z)
    return bool(np.min(eig, initial=0) >= -tol and np.sum(eig > tol) <= m)


def pivots(g, tol):
    # Pivoted Cholesky using only the surviving original jobs.
    r = g.copy()
    indices = []
    while np.max(r.diagonal(), initial=0) > tol:
        i = int(np.argmax(r.diagonal()))
        indices.append(i)
        v = r[i].copy()/np.sqrt(r[i, i])
        r -= np.outer(v, v)
    return indices


def recover(gram, m, read, *, limit=None, tol=1e-8):
    """Return all pair values and a query trace or refuse an inconsistent lift."""
    g = np.asarray(gram, dtype=float).copy()
    if (g.ndim != 2 or g.shape[0] != g.shape[1] or not np.isfinite(g).all()
            or not np.allclose(g, g.T, atol=tol, rtol=0)
            or np.min(np.linalg.eigvalsh(g), initial=0) < -tol):
        raise ValueError("invalid old Gram")
    h = np.zeros_like(g)
    budget = bound(len(pivots(g, tol)), m)
    log = []
    while len(basis := pivots(g, tol)) > 1:
        i, *rest = basis
        scale = np.sqrt(g[i, i])
        a = g[i]/scale
        # H_ij=<xi,J xj>, hence <xj,Ju> is the negative residual row.
        obs = [0.]
        for j in rest:
            if len(log) >= budget or (limit is not None and len(log) >= limit):
                raise RuntimeError("exhausted pair budget")
            value = float(read(i, j))
            if not np.isfinite(value):
                raise ValueError("missing observation")
            log.append((i, j, value))
            obs.append((h[i, j]-value)/scale)
        weights = np.linalg.solve(g[np.ix_(basis, basis)], obs)
        b = weights @ g[basis]
        h += np.outer(b, a) - np.outer(a, b)
        g -= np.outer(a, a) + np.outer(b, b)
        if np.min(np.linalg.eigvalsh(g), initial=0) < -tol:
            raise ValueError("not a contraction")
    if (not certify(np.asarray(gram), h, m)
            or any(abs(h[i, j]-v) > 10*tol for i, j, v in log)):
        raise ValueError("incompatible paired feedback")
    return h, log
