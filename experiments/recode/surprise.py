"""A new residual table is fitted only after all first-stage updates."""
import json
import numpy as np
from agentmem.charter import protect


def run(seed, count, charter, n, delta, size=16384):
    env, codes, new = (np.random.default_rng(seed + k) for k in (100, 300, 600))
    # Only the environment holds these identifiers, assignments and delays.
    i, j = env.integers(0, n, (2, size))
    original = env.choice([-1, 1], size)
    stored = np.fromiter((charter.begin(int(a), (r, s), codes.random())
                          for a, r, s in zip(original, i, j)), np.int8)
    # An unrelated workflow exposes a signed prediction error only now.
    # The learner knows the four-level grid but no shift or polarity.
    shift = new.integers(1, n)
    polarity = new.choice([-1, 1], (2, n))
    u, v = np.indices((n, n))
    goal = (polarity[0, :, None]*polarity[1, None, :]
            *delta**(((u-shift) % n) > ((v-shift) % n)).astype(int))
    measured = 2*new.binomial(count, (1+goal)/2)/count-1
    grid = np.array([-1., -delta, delta, 1.])
    learned = grid[abs(measured[..., None]-grid).argmin(-1)]
    plan = charter.finish(learned)
    out = dict(seed=seed, count=count, incorrect_cells=int((learned != goal).sum()),
               accepted=bool(plan.gain), gain=plan.gain)
    if not plan.gain:
        return out
    for t, symbols in enumerate((i, j), 1):
        for k, symbol in enumerate(symbols):
            stored[k] = plan.step(stored[k], t, symbol, 0, codes.random())
    # Terminal simulator with heterogeneous effects. Use the very same
    # delayed outcome in the full-history comparison and the one-bit vote.
    effect = np.where((i+2*j) % 3 == 0, .75, -.5)
    y = original*np.where(env.random(size) < (1+effect)/2, 1, -1)
    truth = np.mean(effect*goal[i, j])
    return dict(out, estimate=float(np.mean(stored*y)/plan.gain), truth=float(truth),
                reference=float(np.mean(original*y*goal[i, j])))


def summary(rows):
    accepted = [x for x in rows if x["accepted"]]
    return dict(passed=len(accepted), false_accept=sum(bool(x["incorrect_cells"]) for x in accepted),
                missed=sum(bool(x["incorrect_cells"]) for x in rows),
                mae={k: float(np.mean([abs(x[k]-x["truth"]) for x in accepted]))
                     if accepted else None for k in ("estimate", "reference")})


if __name__ == "__main__":
    n, delta = 4, .25
    u, v = np.indices((n, n))
    charter = protect(delta**(u > v).astype(int), delta)
    print(json.dumps(dict(guarantee=charter.guarantee)))
    for count in (32, 128, 512):
        trials = [run(s, count, charter, n, delta) for s in range(32)]
        print(json.dumps(dict(count=count, summary=summary(trials), trials=trials)))
