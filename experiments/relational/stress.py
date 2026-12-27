"""Paired checks after review. Both policies get identical possible measurements."""

from collections import Counter
import json
import numpy as np

from .compiler import factor, transform_rows, validate_or_expand
from .repair import recover
from .study import train, world


def one(seed, changed, sigma, policy, *, steps=512, m=6, n=40):
    rng = np.random.default_rng(seed)
    theta = [0.71, -1.2]
    p = train(world(rng, m, theta), np.eye(2*m))
    _, c, s = p.repair
    a, b = p.update[1, 0, 0]
    c2, s2 = a+b*c, b*s
    ops = world(rng, m, theta)
    alternate = world(rng, m, theta)[1]
    if changed:
        ops[1] = alternate
    x = rng.normal(size=(n, 2*m))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    g = x @ x.T
    bank = np.array([x @ a @ x.T for a in ops])
    bank += rng.normal(scale=sigma, size=bank.shape)
    joint = ((x @ ops[0])*(x @ ops[1])).sum(axis=1) + rng.normal(scale=sigma, size=n)
    actions = list(zip(rng.integers(n, size=steps), rng.integers(2, size=steps)))
    cost = Counter(runs=1)

    def read(tool, i, j):
        cost["queries"] += 1
        return bank[tool, i, j]

    def compare(i):
        cost["queries"] += 1
        return joint[i]

    try:
        h, _ = recover(g, m, lambda i, j: (read(0, i, j)-c*g[i, j])/s)
        if policy == "direct":
            h2, _ = recover(g, m, lambda i, j: (read(1, i, j)-c2*g[i, j])/s2)
            vals, v = np.linalg.eigh(g)
            y = v[:, -2*m:]*np.sqrt(vals[-2*m:])
            inv = np.linalg.pinv(y)
            maps = np.stack([inv @ matrix @ inv.T for matrix in (c*g+s*h, c2*g+s2*h2)])
        elif policy == "checked":
            p, dense, _, _ = validate_or_expand(p, g, h, m, compare,
                                                 lambda i, j: read(1, i, j))
            y, maps = factor(p, dense)
        else:
            raise KeyError(policy)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        cost["refused"] += 1
        return cost
    cost["factor_bytes"] += y.nbytes + maps.nbytes
    for i, a in actions:
        x[i] = x[i] @ ops[a]
        y[i] = transform_rows(y[i], maps[a])
    truth = x @ ops[0] @ x.T
    pred = (transform_rows(y, maps[0]) @ y.conj().T).real
    effect = truth-truth.T
    eligible = np.triu(np.abs(effect)>1e-8, k=1)
    cost["decisions"] += int(eligible.sum())
    cost["wrong"] += int(np.count_nonzero(eligible & ((pred-pred.T)*effect <= 0)))
    return cost


def run(seeds=16):
    table = []
    for sigma in (0., 1e-10, 1e-6):
        for changed in (False, True):
            for policy in ("checked", "direct"):
                totals = Counter(refused=0, wrong=0, decisions=0, factor_bytes=0)
                for seed in range(seeds):
                    totals.update(one(seed, changed, sigma, policy))
                table.append(dict(sigma=sigma, changed=changed, policy=policy, **totals))
    return table


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
