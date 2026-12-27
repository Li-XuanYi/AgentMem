"""Black-box scalar terminal comparisons for concurrently live subjobs."""

from itertools import combinations
import json
import numpy as np

from .compiler import compile_tests, advance, validate_or_expand, factor, transform_rows
from .repair import bound, recover, certify


def transform(x, word, ops):
    for a in word:
        x = x @ ops[a]
    return x


def train(ops, calibration):
    def panel(left, right):
        a = transform(calibration, left, ops)
        b = transform(calibration, right, ops)
        return a @ b.T
    return compile_tests(panel, len(ops))


def world(rng, m, theta):
    # Simulator-only coordinates. A fresh world can have a new job basis.
    q = np.linalg.qr(rng.normal(size=(2*m, 2*m)))[0]
    j = q[:, ::2] @ q[:, 1::2].T
    j -= j.T.copy()
    return [np.cos(a)*np.eye(2*m) + np.sin(a)*j for a in theta]


def trial(seed=5, m=6, r=12, size=40, steps=4096, drift=False, guard=True):
    rng = np.random.default_rng(seed)
    theta = (0.71, -1.2)
    train_ops = world(rng, m, theta)
    p = train(train_ops, np.eye(2*m))
    if p.repair is None:
        raise RuntimeError("no certified repair rule on calibration panel")
    index, offset, scale = p.repair
    w, v = p.tests[index]
    ops = world(rng, m, theta)
    # A drift that does not affect the audited tool. The other tool is no
    # longer represented by the old algebra. Use a new job cohort as well.
    if drift:
        ops[1] = world(rng, m, theta)[1]
    x = rng.normal(size=(size, r)) @ np.linalg.qr(rng.normal(size=(2*m, r)))[0].T
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    old = x @ x.T
    # This is the sole endpoint available for a selected pair of live jobs.
    def probe(i, j):
        val = transform(x[i], w, ops) @ transform(x[j], v, ops)
        return (val - offset*old[i, j])/scale

    h, queries = recover(old, m, probe)
    memory = np.stack([old, offset*old + scale*h])
    verified = certify(old, h, m)
    err0 = np.max(np.abs(memory[index]-transform(x, w, ops) @ transform(x, v, ops).T))
    anchors, extra = [], []
    calibration = p.measurements
    if guard:
        p, memory, anchors, extra = validate_or_expand(
            p, old, h, m,
            lambda i: (x[i] @ ops[0]) @ (x[i] @ ops[1]),
            lambda i, j: (x[i] @ ops[1]) @ x[j])
    y, maps = factor(p, memory)
    # From here on the learner only sees the tool id and operand.
    for _ in range(steps):
        job, tool = rng.integers(size), rng.integers(len(ops))
        y[job] = transform_rows(y[job], maps[tool])
        y = np.frombuffer(y.tobytes(), dtype=y.dtype).copy().reshape(y.shape)
        advance(memory, p, job, tool)
        memory = np.frombuffer(memory.tobytes(), dtype=float).copy().reshape(memory.shape)
        x[job] = x[job] @ ops[tool]
    truth = transform(x, w, ops) @ transform(x, v, ops).T
    small = (transform_rows(y, maps[0]) @ y.conj().T).real
    direction = truth - truth.T
    predicted = memory[index] - memory[index].T
    measured = {tuple(sorted((i, j))) for i, j, _ in queries + extra}
    held = [(i, j) for i, j in combinations(range(size), 2)
            if (i, j) not in measured and abs(direction[i, j]) > 1e-8]
    right = sum(int(predicted[i, j]*direction[i, j] > 0) for i, j in held)
    return dict(full_pairs=int(np.count_nonzero(np.triu(abs(direction)>1e-8, k=1))),
                full_correct=int(np.count_nonzero(np.triu(direction*predicted>0, k=1)
                                                   & (abs(direction)>1e-8))),
                factor_error=float(np.max(np.abs(small-truth))),
                factor_bytes=y.nbytes+maps.nbytes, seed=seed, ambient=2*m, old_rank=r, jobs=size, events=steps, drift=drift,
                program=p.tests, calibration=calibration, guarded=guard,
                checks=len(anchors), extra_pairs=len(extra), budget=bound(r, m),
                old_pair_scores=size*(size+1)//2, skew_baseline=r*(r-1)//2,
                queries=len(queries), passed_lift=verified, initial_max_error=float(err0),
                held_pairs=len(held), correct=right,
                always_first=sum(int(direction[i, j] > 0) for i, j in held),
                final_max_error=float(np.max(np.abs(memory[index]-truth))),
                old_bytes=old.nbytes, memory_bytes=memory.nbytes, transition_bytes=p.update.nbytes,
                sandbox_live_bytes=x.nbytes, sandbox_ops_bytes=sum(t.nbytes for t in ops))


def run():
    eye = np.eye(4)
    rng = np.random.default_rng(4)
    cases = ([eye], world(rng, 2, [0.8]), [np.diag([1., 2., 3., 4.])],
             [rng.normal(size=(4, 4)) for _ in range(2)])
    return {"closure": [dict(tests=len(p.tests), scores=p.measurements, repair=p.repair is not None)
                        for p in (train(c, eye) for c in cases)],
            "transfer": [trial(r=r) for r in (4, 7, 9, 11, 12)] + [trial(drift=True, guard=False), trial(drift=True)]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
