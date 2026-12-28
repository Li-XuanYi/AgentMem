"""The training routines consume features, exposure masks and one bit only."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax, expit

from .features import I, J

RIDGE = 4.0


def menu(k):
    picks = np.asarray(list(combinations(range(10), k)))
    mask = np.zeros((len(picks), 10))
    np.put_along_axis(mask, picks, 1, axis=1)
    return picks, mask, mask[:, I]*mask[:, J]


def optimize(item, pair=None, k=5):
    choices, one, two = menu(k)
    value = item @ one.T
    if pair is not None:
        value += pair @ two.T
    return choices[value.argmax(axis=1)]


def draw(n, seed, fixed=False):
    order = np.random.default_rng(seed).random((n, 12)).argsort(axis=1)
    if fixed:
        order = order[order < 10].reshape(n, 10)
    all_slots = np.zeros((n, 12))
    np.put_along_axis(all_slots, order[:, :5], 1, axis=1)
    return all_slots[:, :10]


def contrasts(mask, reward, flat=False, baseline=.15):
    count = mask.sum(1, keepdims=True)
    g = count/10 if flat else (5-count)/2
    gh = g*g if flat else (count == 3)
    signal = reward[:, None] - baseline
    return (signal*(mask-g),
            signal*(mask[:, I]*mask[:, J] - g*(mask[:, I]+mask[:, J]) + gh))


def ridge(x, y):
    mat = x.reshape(-1, x.shape[-1])
    return np.linalg.solve(mat.T @ mat + RIDGE*np.eye(mat.shape[1]), mat.T @ y.ravel())


def inverse(u, v):
    total = np.zeros_like(u)
    for col in (I, J):
        np.add.at(total.T, col, v.T)
    return u-1.5*total, 3.75*v


def fit_moments(x, p, mask, reward):
    u, v = contrasts(mask, reward)
    real_u, real_v = contrasts(mask, reward, flat=True)
    # x,p were centered over the ten items or 45 pairs within each question.
    w = ridge(x, u)
    if not np.allclose(w, ridge(x, real_u), atol=1e-10, rtol=0):
        raise AssertionError("singleton cancellation failed")
    pair = mask[:, I]*mask[:, J]
    logged = np.column_stack((np.einsum("bi,bij->bj", mask, x),
                              np.einsum("bi,bij->bj", pair, p),
                              np.eye(3)[mask.sum(1).astype(int)-3]))
    return w, ridge(p, v), ridge(p, real_v), ridge(logged, reward)


def moment_scores(params, x, p):
    w, second, flat, direct = params
    a = x @ w
    d = x.shape[2]
    return {"A": inverse(a, p @ second), "flat": inverse(a, p @ flat),
            "additive": (a, None), "direct": (x @ direct[:d], p @ direct[d:-3])}


def unpack(theta, x, p, z, mode):
    d = x.shape[2]
    logq = log_softmax(z + x @ theta[:d], axis=1)
    null = np.broadcast_to(theta[-1], (len(z), 1))
    if mode == "point":
        return np.column_stack((logq, null)), np.exp(logq)
    edges = logq[:, I]+logq[:, J]+theta[-2]
    if mode == "pair":
        edges += p @ theta[d:-2]
    return np.column_stack((logq, edges, null)), np.exp(logq)


def events(mask, y, mode):
    """Hypotheses consistent with each observed success or failure."""
    hit = [mask.astype(bool)]
    if mode != "point":
        hit.append(hit[0][:, I] & hit[0][:, J])
    hit.append(np.zeros((len(y), 1), bool))
    return np.column_stack(hit) == y[:, None]


def likelihood(theta, x, p, z, event, mode):
    logits, q = unpack(theta, x, p, z, mode)
    consistent = np.where(event, logits, -np.inf)
    norm = np.logaddexp.reduce(logits, axis=1)
    subset = np.logaddexp.reduce(consistent, axis=1)
    grad = np.exp(logits-norm[:, None])-np.exp(consistent-subset[:, None])
    g = grad[:, :10].copy()
    out = np.empty_like(theta)
    d = x.shape[2]
    if mode != "point":
        edges = grad[:, 10:-1]
        g += edges @ INCIDENCE
        out[-2] = edges.sum()
        if mode == "pair":
            out[d:-2] = np.einsum("ij,ijk->k", edges, p)
    g -= q*g.sum(1, keepdims=True)
    out[:d] = np.einsum("ij,ijk->k", g, x)
    out[-1] = grad[:, -1].sum()
    return float((norm-subset).sum() + .5*RIDGE*(theta @ theta)), out + RIDGE*theta


INCIDENCE = np.eye(10)[I] + np.eye(10)[J]


def fit_latent(x, p, z, mask, y, mode):
    d = x.shape[2] + {"point": 1, "product": 2, "pair": 2+p.shape[2]}[mode]
    fit = minimize(likelihood, np.zeros(d), jac=True, method="L-BFGS-B",
                   args=(x, p, z, events(mask, y, mode), mode),
                   options={"ftol": 1e-10, "maxiter": 200})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def latent_scores(theta, x, p, z, mode):
    mass = softmax(unpack(theta, x, p, z, mode)[0], axis=1)
    return mass[:, :10], None if mode == "point" else mass[:, 10:-1]


def fit_full(x, z, gold):
    """Separate privileged control with all binary labels in the pool."""
    def objective(w):
        u = z + x @ w[:-1] + w[-1]
        err = expit(u)-gold
        loss = (np.logaddexp(0, u)-gold*u).sum()
        grad = np.r_[np.einsum("ij,ijk->k", err, x), err.sum()]
        return loss+.5*RIDGE*(w @ w), grad+RIDGE*w
    fit = minimize(objective, np.zeros(x.shape[2]+1), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x
