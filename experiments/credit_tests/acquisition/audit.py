"""Evaluation-only audit of observable cue visits and macro-action bias."""
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from . import study


class Observer:
    def __init__(self, env):
        self.env = env

    def reset(self):
        self.seen = False
        return self.env.reset()

    def step(self, a):
        obs, r, done, info = self.env.step(a)
        if obs[0] == 0 and obs[1] != 0:
            self.seen = True
        return obs, r, done, info


def reachable(env):
    # Check both reward targets and every possible final action before using
    # the observer to count informative visits in previously logged trials.
    observed = {}
    for p in range(16):
        flags = set()
        for a in range(4):
            for target_seed in (0, 1):
                study.episode(env, study.mapping(0, False), p, lambda _: a, target_seed)
                flags.add(env.seen)
        if len(flags) != 1:
            raise ValueError("Cannot reconstruct visits independently of selected suffix")
        observed[p] = int(flags.pop())
    return observed


def summarize(raw, observed):
    count = Counter()
    used = Counter()
    final = Counter()
    n = 0
    for r in raw:
        if not r["active"] or not r["permuted"]:
            continue
        n += 1
        acts, _ = study.mapping(r["seed"], True)
        def flag(p):
            return observed[4 * acts[p // 4] + acts[p % 4]]
        for method, d in r["methods"].items():
            count[method] += sum(flag(p) * v for p, v in enumerate(d["visits"]))
            used[method] += d["lookups"]
            final[method] += flag(d["checkpoints"]["256"]["path"])
    return {m: dict(early=used[m]/n, any=count[m]/n,
                    later_only=(count[m]-used[m])/n, final_fraction=final[m]/n)
            for m in count}


def random_rollout(env):
    # Independent descriptive check, excluded from all primary method comparisons.
    outcomes = []
    for s in range(100, 132):
        rng = random.Random(s)
        for t in range(1, 257):
            np.random.seed(10000*s+t)
            env.reset()
            value = 0.
            while True:
                _, r, done, _ = env.step(rng.randrange(4))
                value += r
                if done:
                    outcomes.append((value, r))
                    break
    return dict(n=len(outcomes), total_steps=len(outcomes)*253,
                avg_return=float(np.mean([x for x, _ in outcomes])),
                terminal_hits=int(sum(hit for _, hit in outcomes)))


if __name__ == "__main__":
    env = Observer(study.create(study.load_env(), 250, True))
    flags = reachable(env)
    report = dict(random=random_rollout(env), path_checks=128, path_check_steps=128*253)
    for name in ("records", "new_seeds"):
        file = Path(".aris/r36") / (name + ".json")
        if file.exists():
            report[name] = summarize(json.loads(file.read_bytes()), flags)
    (study.HERE / "visits.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(report)
