"""Shared linear scorer for eight possible last items and a no-difference class."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax


def _design(x, base, context, loss):
    if loss not in ("log", "direct", "conditional"):
        raise ValueError(f"unknown loss: {loss}")
    x, base, context = (np.asarray(a, dtype=float) for a in (x, base, context))
    if x.ndim != 3 or x.shape[1] != 8 or base.shape != x.shape[:2]:
        raise ValueError("expected x (N, 8, D) and base (N, 8)")
    if context.ndim != 2 or len(context) != len(x):
        raise ValueError("expected context (N, C)")
    if not all(np.isfinite(a).all() for a in (x, base, context)):
        raise ValueError("features and offsets must be finite")
    return x, base, context


def _logits(w, x, base, context, loss):
    d = x.shape[2]
    scores = base + np.einsum("nid,d->ni", x, w[:d])
    if loss == "conditional":
        return scores
    null = np.einsum("nc,c->n", context, w[d:])
    return np.column_stack((scores, null))


def prob(w, x, base, context, *, loss="log"):
    """Return (N, 8) probabilities. Only conditional renormalizes over the eight items."""
    x, base, context = _design(x, base, context, loss)
    w = np.asarray(w, dtype=float)
    if w.shape != (x.shape[2] + context.shape[1],) or not np.isfinite(w).all():
        raise ValueError("expected D+C finite coefficients")
    return softmax(_logits(w, x, base, context, loss), axis=1)[:, :8]


def _value_grad(w, x, base, context, y, weights, loss, reg):
    """Evaluate the regularized objective on active rows with unit-sum weights."""
    scores = _logits(w, x, base, context, loss)
    rows = np.arange(len(y))
    if loss == "direct":
        p = softmax(scores, axis=1)
        # Sum of the 28 squared pair differences = 8 times centered sum of squares.
        error = p.copy()
        error[rows, y] -= 1
        error[:, 8] = 0
        error[:, :8] -= error[:, :8].mean(axis=1, keepdims=True)
        values = (8 / 7) * np.einsum("ni,ni->n", error, error)
        # Apply the full nine-class softmax Jacobian, including the null logit.
        projected = np.einsum("ni,ni->n", p, error)
        delta = (16 / 7) * p * (error - projected[:, None])
    else:
        logp = log_softmax(scores, axis=1)
        values = -logp[rows, y]
        delta = np.exp(logp)
        delta[rows, y] -= 1

    delta *= weights[:, None]
    grad = reg * w
    d = x.shape[2]
    grad[:d] += np.einsum("ni,nid->d", delta[:, :8], x)
    if loss != "conditional":
        grad[d:] += np.einsum("n,nc->c", delta[:, 8], context)
    value = np.einsum("n,n->", weights, values) + 0.5 * reg * (w @ w)
    return float(value), grad


def fit(x, base, context, y, *, loss="log", reg=0.01, weights=None, nonnegative=False):
    """Fit D shared coefficients and C null coefficients from labels 0..8.

    Conditional training excludes label 8 before normalizing the row weights.
    Its unused null coefficients stay at zero. All coefficients receive L2.
    """
    x, base, context = _design(x, base, context, loss)
    y = np.asarray(y)
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or ((y < 0) | (y > 8)).any():
        raise ValueError("expected one integer label from 0 to 8 per row")
    if not np.isfinite(reg) or reg < 0:
        raise ValueError("reg must be finite and nonnegative")
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != y.shape or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("expected one finite nonnegative weight per row")
    active = weights > 0
    if loss == "conditional":
        active &= y < 8
    if not active.any():
        raise ValueError("no positive-weight training rows for this loss")
    if not active.all():
        x, base, context, y, weights = (a[active] for a in (x, base, context, y, weights))
    # Preserve relative weights even if their unscaled sum would overflow.
    weights = weights / weights.max()
    weights /= weights.sum()

    start = np.zeros(x.shape[2] + context.shape[1])
    result = minimize(
        _value_grad, start, args=(x, base, context, y, weights, loss, reg),
        method="L-BFGS-B", jac=True, bounds=[(0, None)] * len(start) if nonnegative else None,
        options={"ftol": 1e-11, "gtol": 1e-7},
    )
    stats = dict(loss=loss, success=bool(result.success), message=str(result.message),
                 nit=int(result.nit), fun=float(result.fun), n=len(y))
    return result.x, stats
