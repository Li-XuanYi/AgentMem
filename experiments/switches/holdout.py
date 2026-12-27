"""Post-review test: no silent-stale examples in training. No retuning."""

import json
from random import Random
from statistics import mean

from . import blinding as raw
from .retail_env import build
from .search import compare, run_wire
from .study import CODES, events, load_table, score


def paired(rows, arm, control):
    """Descriptive paired seed bootstrap, NOT a task-population interval."""
    rng = Random(1709)
    diff = [r[arm]["hits"]-r[control]["hits"] for r in rows]
    draws = sorted(sum(rng.choices(diff, k=len(rows)))/len(rows) for _ in range(10000))
    return dict(mean=mean(diff), differences=diff, resampled95=[draws[249], draws[9749]])


def run():
    data = build(raw=True)
    train = [r for r in data if r["split"] == "train" and r["channel"] != "stale"]
    test = [r for r in data if r["split"] == "test" and r["channel"] == "stale"]
    assert len(train) == 16 and len(test) == 32
    jobs = [(events(r), r["rewards"]) for r in train]
    results = []
    for seed in range(10):
        outcomes = {}
        for mode, case in compare(sorted(CODES), jobs, seed).items():
            assert case["samples"] == 90112 and case["max_test_bytes"] <= 512
            policy = load_table(case["program"])
            outcomes[mode] = score(test, [run_wire(policy, events(r)) for r in test])
        for bits, mode in ((6, "coarse"), (16, "refined")):
            multiplier = 257+2*seed
            bank = raw.Bank(train, multiplier, seed)
            rules, _ = raw.discover(bank.query, final=bits, screen=1984 if bits == 6 else 1024,
                                    rounds=6, stop=False)
            assert bank.samples == 860160
            wire = raw.encode(multiplier, rules)
            assert len(wire)+4 <= 512
            outcomes[mode] = score(test, [raw.predict(wire, r["frames"], 31) for r in test])
        results.append(outcomes)
    manual = score(test, [-1 if any(r["obs"][i]>0 for i in (0, 3, 5)) else 1 for r in test])
    return dict(train=len(train), test=len(test), table_draws=90112, text_draws=860160,
                ledger=manual, trials=results, grow_vs_flat=paired(results, "grow", "flat"),
                grow_vs_reset=paired(results, "grow", "reset"),
                refined_vs_coarse=paired(results, "refined", "coarse"))


if __name__ == "__main__":
    print(json.dumps(run()))
