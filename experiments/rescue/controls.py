"""Post-freeze checks. Joint trials per cohort are capped at one here."""

from collections import Counter
import json
import random

from .learn import propose, verify
from .negative import Record, encode, lift, record
from .study import new_pair
from .synth import score
from .worlds import retail


def training_rows(seed, noise):
    # Same executed action for every control. Noise affects the initial log only.
    rng = random.Random(500+seed)
    flip = random.Random(107*seed)
    log = retail("train", seed, trial=rng)
    positive, negative = [], []
    for t in log:
        (plan, y), = t.wins.items()
        row = record(t, plan, 6)
        if y ^ (flip.random() < noise):
            # One successful pair fixes two single read values.
            for sig, decision in zip(row.endpoints, plan):
                positive.append(Record((sig, sig), (1-decision, 1-decision)))
        else:
            negative.append(row)
    return negative, positive


def run(seeds=12):
    test = retail()
    result = {}
    for noise in (0., 0.05):
        group = result[str(noise)] = {}
        for seed in range(1, seeds+1):
            negative, positive = training_rows(seed, noise)
            for name, data, method, budget in (
                ("negative_unchecked", negative, None, 0),
                ("positive_only", positive, "joint", 0),
                ("positive_unchecked", positive, None, 0),
                ("all_observations", negative+positive, "joint", 0),
                ("anchor_1", negative, "direct", 1),
                ("balanced_1", negative, "balanced", 1),
                ("joint_1", negative, "joint", 1),
                ("all_observations_1", negative+positive, "joint", 1),
            ):
                bill = Counter()
                if method is None:
                    ids, edges = lift(data, 6)
                    guess = propose(ids, edges) if ids else None
                    p = guess[1] if guess is not None else None
                else:
                    p, _ = verify(data, new_pair(seed, bill), policy=method, budget=budget)
                t = group.setdefault(name, Counter())
                t["seeds"] += 1
                t.update(bill)
                t["archive_peak"] = max(t["archive_peak"], len(encode(data)))
                if p:
                    t["issued"] += 1
                    t.update(score(p, test))
                else:
                    t["refused"] += 1
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
