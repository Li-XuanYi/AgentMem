"""Discover distinctions from delayed dispatch outcomes and protect a prior score."""
import json
import random
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

from agentmem.promises import learn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "join"))
from sql_workload import table


def run(rewards, starts=32, trials=32768, fill=True):
    effects = {h: () for n in range(6) for h in product((0, 1), repeat=n)}
    for word, (left, right) in rewards.items():
        effects[word] = ((right-left)//2,)
    model = replace(learn(effects, starts), fill=fill)
    m = model.margin
    try:
        learn(effects, starts, budget=model.width-1)
    except OverflowError as fail:
        assert fail.args[0] == model.width
    else:
        raise AssertionError("lower bound")
    score = [2*i/(model.width-1)-1 for i in range(model.width)]
    for w in rewards:
        reachable = set(range(m, m+starts))
        for t, symbol in enumerate(w):
            after = set()
            for i in reachable:
                l, r = model.endpoints(t, i, symbol)
                assert l <= i <= r
                after.update((l, r))
            reachable = after
        assert all(model.read(6, i) == effects[w] for i in reachable)
    rng = random.Random(73)
    words = list(rewards)
    success = constant = 0
    error = square = variation = 0.
    for _ in range(trials):
        old = index = rng.randrange(m, m+starts)
        w = rng.choice(words)
        for t, x in enumerate(w):
            a, b = model.endpoints(t, index, x)
            variation += (score[b]-score[index])*(score[index]-score[a])
            index = model.update(t, index, x, score, rng.random())
        chosen = int(model.read(6, index)[0] > 0)
        success += rewards[w][chosen] == 1
        constant += rewards[w][0] == 1
        drift = score[index]-score[old]
        error += drift
        square += drift**2
    return dict(starts=starts, classes=list(map(len, model.depths)),
                width=model.width, exact_separate_states=starts*max(map(len, model.depths)),
                words=len(words), trials=trials, success=success/trials,
                fixed_first=constant/trials, old_bias=error/trials,
                old_mse=square/trials, expected_variation=variation/trials)


if __name__ == "__main__":
    base = table()
    # Counterfactual workload with two equally good actions on each prefix.
    flat = {w: (a, a) for w, (a, b) in base.items()}
    print(json.dumps(dict(dispatch=run(base), endpoints=run(base, fill=False),
                          flat=run(flat)), indent=2))
