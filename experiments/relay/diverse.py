"""Five heterogeneous task versions. The pilot uses exact population moments.

No label in an old response table is read by the cross-task sign solver.
Table access below implements the simulator and the separate verifier.
"""
import json
import sys
from pathlib import Path

import numpy as np

from agentmem.relay import Relations
from lab import channel, contact, reconstruction, strength
from feedback import Coupled

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "join"))
from sql_workload import table


def tasks():
    # Last arm is now an ordinary event. Rescale to put both reflected
    # worlds in the admissible interior. SQL correctness is a noisy reward.
    sql = np.asarray(list(table().values()), float).ravel()
    bits = np.array(list(np.ndindex((2,)*5)))
    vote = np.sign(bits.sum(1) - 2.5)
    parity = (-1.)**np.array(list(np.ndindex((2,)*9))).sum(1)
    return [.6*(sql-sql.mean()), -.75*vote, channel(2, 821), -.85*parity, channel(4, 123)]


def build():
    fitted = []
    for i, f in enumerate(tasks()):
        lab = Coupled(f, i+9, None)
        c = lab.train(1e-6, 16)
        p, value = c.compile()
        assert abs(abs(strength(f, p))-value) < 1e-8
        fitted.append((f, c, p, lab.calls))
    return fitted


def trial(fitted, seed, n):
    rng = np.random.default_rng(seed)
    jobs, memory = [], []
    tree = Relations()
    before = []
    for i, (f, concept, port, calls) in enumerate(fitted):
        f = f * rng.choice((-1, 1))
        jobs.append((f, port))
        memory.append((concept, f))  # f is used only by the external verifier
        if i:
            p = contact(jobs[-2:], n, rng)
            if p != 0:
                tree.add(3 << (i-1), 1 if p > 0 else -1)
        if len(jobs) > 3:
            jobs.pop(0)  # only adjacent job pairs and the last triple can meet
        before.append([tree.read(1<<j) for j in range(i+1)])
    assert all(s is None for row in before for s in row)
    # The first two environments never run again. A single repetition of
    # the three-way experiment means two regimes with n triples per regime.
    t = contact(jobs, n, rng)
    if t:
        tree.add(28, 1 if t > 0 else -1)
    errors = [reconstruction(f, c, tree.read(1<<i))
              for i, (c, f) in enumerate(memory)]
    return dict(seed=seed, jobs=22*n, errors=errors, all_correct=all(
        e is not None and e < 1e-7 for e in errors))


if __name__ == "__main__":
    store = build()
    print(json.dumps({"pilots": [dict(length=len(c.writer), strength=c.compile()[1],
                                      width=max(map(len, c.writer)), calls=q)
                                 for f, c, p, q in store],
                      "runs": [trial(store, seed, n)
                               for n in (32, 256, 2048) for seed in range(64)]}, indent=1))
