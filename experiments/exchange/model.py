"""Fixed action space, shared item scores and conditionally informative supervision."""
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from experiments.delivery_credit import inputs
from experiments.fragment_index.data import read, SOURCE, HASH
from . import design, objective

CONTROLS = {
    "j1": ["direct", "real", "conditional", "noprior", "point"],
    "j2": ["coverage", "raw", "random", "shuffle", "equal", "bridge_direct"],
}
BRIDGE = {
    "j2": [11, 13], "coverage": [11], "raw": [11, 12], "random": [11, 14],
    "shuffle": [11, 15], "equal": [11, 16], "bridge_direct": [11, 13],
}
FULL = ["j1", *CONTROLS["j1"], *BRIDGE]
FOLDS = ("j1", "direct", "j2", "raw")


def labels(train):
    packets, gold = inputs.locomo(read(SOURCE, HASH[SOURCE]))
    if len(packets) != 10 or len(gold) != len(train["ids"]):
        raise ValueError("training cohort changed")
    targets = []
    for ids, support in zip(train["ids"], gold, strict=True):
        where = {doc: i for i, doc in enumerate(ids)}
        targets.append(design.targets([where.get(d, -1) for d in support]))
    y, all_win, point = map(np.stack, zip(*targets))
    train.update(y=y, all_win=all_win, point=point)
    report = {}
    for name, keep in (("real", 2), ("expanded", len(design.KEEP))):
        w = y[:, :keep]
        decisive = w < 8
        report[name] = dict(rows=w.size, questions=len(w), decisive=int(decisive.sum()),
                            informative_questions=int(decisive.any(axis=1).sum()),
                            already_complete=int(all_win[:, :keep].sum()),
                            impossible=int((~decisive & ~all_win[:, :keep]).sum()),
                            calls=w.size*9, visits=w.size*44)
    report["expanded"].update(unique_calls=len(y)*(len(design.KEEP)+len(design.UNIQUE)),
                              unique_visits=len(y)*(4*len(design.KEEP)+5*len(design.UNIQUE)))
    return report


def _fit_point(x, base, truth):
    z, y = base.ravel(), truth.ravel()
    f = x.reshape(len(y), -1)

    def loss(w):
        scores = z + f @ w
        err = expit(scores)-y
        return (np.mean(np.logaddexp(0, scores)-scores*y) + .005*(w@w),
                err @ f / len(y) + .01*w)

    opt = minimize(loss, np.zeros(f.shape[1]), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-7, "ftol": 1e-11})
    return opt.x, dict(n=len(y), loss="point", success=bool(opt.success), message=str(opt.message),
                       nit=int(opt.nit), fun=float(opt.fun))


def _features(d, m, mask, count):
    x = d["x"][:, :count]
    if m in BRIDGE:
        x = np.take(x, BRIDGE[m], axis=-1)
    else:
        x = x[:, :, :, :14]
    x = x[mask].reshape(-1, 8, x.shape[-1])
    base = d["base"][:, :count][mask].reshape(-1, 8)
    ctx = d["context"][:, :count][mask].reshape(-1, d["context"].shape[-1])
    if m == "noprior":
        base = np.zeros_like(base)
    return x, base, ctx


def _loss(m):
    if m in ("direct","bridge_direct"):
        return "direct"
    if m in BRIDGE or m == "conditional":
        return "conditional"
    return "log"


def train(d, methods=FULL, mask=slice(None)):
    params, stats = {}, {}
    for name in methods:
        count = 2 if name == "real" else len(design.KEEP)
        x, base, ctx = _features(d, name, mask, count)
        y = d["y"][:, :count][mask].ravel()
        if name == "point":
            w, stat = _fit_point(x, base, d["point"][mask])
        else:
            # A question with many distinguishable retained sets should not
            # outweigh another one just because it generated more active rows.
            weights = None
            if _loss(name) == "conditional":
                active = (y.reshape(-1, count) < 8).sum(axis=1)
                weights = np.repeat(1/np.maximum(active, 1), count)
            w, stat = objective.fit(x, base, ctx, y, loss=_loss(name), weights=weights,
                                    nonnegative=name in BRIDGE)
        if not stat["success"] or not np.isfinite(w).all():
            raise ValueError(f"{name}: {stat}")
        params[name], stats[name] = w.tolist(), stat
    return params, stats


def differences(score):
    pair = score.reshape(-1, 2, 8)
    return pair[:, :, 1:]-pair[:, :, :1]


def predict(params, d, mask=slice(None), add_controls=True):
    predictions = {}
    for name, weights in params.items():
        x, base, ctx = _features(d, name, mask, 2)
        if name == "point":
            p = expit(base+x@np.asarray(weights))
        else:
            p = objective.prob(weights, x, base, ctx, loss=_loss(name))
        predictions[name] = differences(p)
    if add_controls:
        x, base, _ = _features(d, "j1", mask, 2)
        methods = dict(gap=2*base, short=-x[:, :, 5], long=x[:, :, 5],
                       fusion=.6*x[:, :, 0]+.4*x[:, :, 2],
                       group=base+x[:, :, 8], adjacent=base+x[:, :, 9],
                       linear_neighbor=base+x[:, :, 10], nearest=base+x[:, :, 6],
                       mmr=base-x[:, :, 6])
        predictions.update({name: differences(v) for name, v in methods.items()})
    return predictions


def validation(d):
    """Out-of-dialogue validation. Do not use it to choose methods."""
    rows = []
    for packet in range(10):
        val = d["group"] == packet
        assert val.any() and not val.all()
        params, _ = train(d, FOLDS, ~val)
        deltas = predict(params, d, val, add_controls=False)
        y = d["y"][val, :2]
        old = (y == 0) | d["all_win"][val, :2]
        if not (old[:, 0] == old[:, 1]).all():
            raise AssertionError("the original set must have a unique outcome")
        baseline = old[:, 0]
        row = {"n": len(y), "cross": int(baseline.sum())}
        for m, scores in deltas.items():
            flat = scores.reshape(len(y), 14)
            choices = flat.argmax(axis=1)
            selected = flat.max(axis=1) > 0
            which, candidate = np.divmod(choices, 7)
            idx = np.arange(len(y)), which
            after = np.where(selected, (y[idx] == candidate+1) | d["all_win"][val][idx], baseline)
            row[m] = dict(correct=int(after.sum()), selected=int(selected.sum()),
                          gain=int((after & ~baseline).sum()), loss=int((baseline & ~after).sum()))
        rows.append(row)
        print("held-out dialogue", len(rows), row["n"], flush=True)
    summary = {"n": sum(r["n"] for r in rows), "cross": sum(r["cross"] for r in rows)}
    for m in FOLDS:
        stats = sum((Counter(r[m]) for r in rows), Counter())
        summary[m] = {key: stats[key] for key in ("correct", "selected", "gain", "loss")}
    return dict(folds=rows, total=summary)
