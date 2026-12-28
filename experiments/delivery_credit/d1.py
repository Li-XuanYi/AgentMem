"""Full-label ranking objectives for the D1 experiment. See D1.md."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


METHODS = ("d1", "d1_pair", "d1_uniform", "d1_hard", "d1_lsep", "d1_lr")
L2 = 1e-3
OPTIONS = dict(maxiter=300, maxls=50, ftol=1e-12, gtol=1e-7)


def _groups(counts):
    """First offset of each group, and group index of each member."""
    starts = np.cumsum(counts) - counts
    return starts, np.repeat(np.arange(len(counts)), counts)


def _pool(values, groups, hard=False):
    """Segmented logsumexp or maximum, with derivative per input."""
    starts, group = groups
    peak = np.maximum.reduceat(values, starts)
    shifted = values - peak[group]
    mass = (shifted == 0).astype(float) if hard else np.exp(shifted)
    total = np.add.reduceat(mass, starts)
    # A tie in the hard maximum gives equal shares of a valid subgradient.
    return (peak if hard else peak + np.log(total)), mass / total[group]


class _Batch:
    """Pack ragged questions once. Each pair stores only two row indices."""

    def __init__(self, xs, gold, costs):
        if not len(xs) == len(gold) == len(costs):
            raise ValueError("xs, gold and costs must have matching lengths")
        rows, signs, balanced = [], [], []
        pair_i, pair_j, weights, uniform = [], [], [], []
        per_negative, per_question = [], []
        offset = 0
        for features, labels, cost in zip(xs, gold, costs):
            x = np.asarray(features, dtype=np.float64)
            c = np.asarray(cost, dtype=np.float64)
            pos = np.asarray(labels)
            if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
                raise ValueError("expected finite 2-D feature matrices")
            if c.shape != (len(x),) or not np.isfinite(c).all() or np.any(c <= 0):
                raise ValueError("expected one positive finite byte cost per row")
            if (pos.ndim != 1 or not pos.size or pos.dtype.kind not in "iu"
                    or pos[0] < 0 or pos[-1] >= len(x) or np.any(pos[1:] <= pos[:-1])):
                raise ValueError("gold must contain sorted, unique, in-range indices")
            sign = np.ones(len(x))
            sign[pos] = -1
            neg = np.flatnonzero(sign > 0)
            if not len(neg):
                continue
            rows.append(x)
            signs.append(sign)
            balanced.append(np.where(sign > 0, 0.5 / len(neg), 0.5 / len(pos)))
            weights.append(c[neg] / c[neg].sum())
            uniform.append(np.full(len(neg), 1.0 / len(neg)))
            # Contiguous by question, then negative, then positive.
            pair_i.append(offset + np.repeat(neg, len(pos)))
            pair_j.append(offset + np.tile(pos.astype(np.intp), len(neg)))
            per_negative.append(np.full(len(neg), len(pos)))
            per_question.append(len(neg) * len(pos))
            offset += len(x)
        if not rows:
            raise ValueError("training requires a question with both classes")
        self.x = np.concatenate(rows)
        self.sign = np.concatenate(signs)
        self.balanced = np.concatenate(balanced)
        self.i = np.concatenate(pair_i)
        self.j = np.concatenate(pair_j)
        self.cost = np.concatenate(weights)
        self.uniform = np.concatenate(uniform)
        counts = np.concatenate(per_negative)
        self.by_negative = _groups(counts)
        self.by_question = _groups(per_question)
        self.pair_weight = np.repeat(self.cost / counts, counts)
        self.size = len(rows)

    def objective(self, w, method):
        f = np.einsum("nd,d->n", self.x, w)
        if method == "d1_lr":
            t = self.sign * f
            loss = np.sum(self.balanced * np.logaddexp(0, t))
            df = self.balanced * self.sign * expit(t)
        else:
            gap = f[self.i] - f[self.j]
            if method == "d1_pair":
                loss = np.sum(self.pair_weight * np.logaddexp(0, gap))
                dg = self.pair_weight * expit(gap)
            else:
                groups = self.by_negative
                weight = self.cost
                if method == "d1_lsep":
                    groups, weight = self.by_question, 1.0
                elif method == "d1_uniform":
                    weight = self.uniform
                elif method not in ("d1", "d1_hard"):
                    raise ValueError(method)
                t, share = _pool(gap, groups, hard=method == "d1_hard")
                loss = np.sum(weight * np.logaddexp(0, t))
                dg = share * (weight * expit(t))[groups[1]]
            df = np.bincount(self.i, dg, minlength=len(f))
            df -= np.bincount(self.j, dg, minlength=len(f))
        grad = np.einsum("nd,n->d", self.x, df)
        return loss / self.size + 0.5 * L2 * (w @ w), grad / self.size + L2 * w


def fit(xs, gold, costs):
    """Train six independent linear rankers on the same covered questions."""
    batch = _Batch(xs, gold, costs)
    models, runs = {}, {}
    for name in METHODS:
        result = minimize(batch.objective, np.zeros(batch.x.shape[1]), args=(name,),
                          jac=True, method="L-BFGS-B", options=OPTIONS)
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise FloatingPointError(f"non-finite {name} fit")
        models[name] = result.x.tolist()
        runs[name] = dict(nit=int(result.nit), nfev=int(result.nfev),
                          njev=int(result.njev), success=bool(result.success),
                          status=int(result.status), message=str(result.message),
                          objective=float(result.fun), grad_inf=float(abs(result.jac).max()))
    return models, dict(input_questions=len(xs), train_questions=batch.size,
                        all_positive_skipped=len(xs) - batch.size, prefix_calls=0,
                        optimizers=runs)


def scores(models, x):
    """Return one higher-is-better score vector per model, without labels."""
    x = np.asarray(x, dtype=np.float64)
    return {name: x @ w for name, w in models.items()}
