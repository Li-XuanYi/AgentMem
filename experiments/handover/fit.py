"""Train priorities solely from supplier cases. Do not import the test runner."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import generate_world

from .codec import FAMILIES, PRIORITIES, candidates, pack, profile, unpack
from .policy import advance
from .source import run

MODEL = Path(__file__).with_name("model.json")


def roll(start, day, events, costs, order=None):
    case, outcomes = start, []
    costs["rolls"] += 1
    for d in range(day + 1, 15):
        today = events.get(d, ())
        case, out = advance(case, d, today, costs)
        outcomes.append(out)
        if case is not None and d < 14 and order is not None:
            case = unpack(pack(case, out[2], order, today), order)
            costs["recodes"] += 1
    return outcomes


def loss(truth, predicted):
    total, first = 0, None
    for (a, t, r), (b, u, s) in zip(truth, predicted, strict=True):
        errors = [int(x != y) for x, y in zip(a, b, strict=True)]
        if first is None:
            if errors:
                first = errors[0]
            elif t is not None:
                first = int(t != u)
        total += sum(errors) + (t != u) + (r != s)
    return total, first or 0


def training_seed(seed):
    world = generate_world(seed, 14)
    _, checkpoints, traces = run(world)
    stats, cost, direct = Counter(), Counter(), Counter()
    for name, days in checkpoints.items():
        first = min(days)
        if days[first].family != FAMILIES[0]:
            continue
        events = traces[name]
        stats["cases"] += 1
        # No differences are possible before the first write.
        if first < 14:
            truth = roll(days[first], first, events, cost)
            for j, order in enumerate(PRIORITIES):
                recovered = unpack(pack(days[first], days[first].report(first), order), order)
                pred = roll(recovered, first, events, cost, order)
                direct[str(j)] += loss(truth, pred)[0]
        for day, case in days.items():
            if day == 14:
                continue
            stats["writes"] += 1
            report = case.report(day)
            base = pack(case, report, "base")
            opts = list(candidates(tuple(profile(case, report))))
            stats["writes_with_choice"] += int(len(opts) > 1)
            truth = roll(case, day, events, cost)

            def test(*codes):
                return loss(truth, roll(unpack(base, "base", codes), day, events, cost))

            initial, short = test()
            stats["base_loss"] += initial
            gains = {}
            for k, _, code in opts:
                long_loss, one = test(code)
                stats[f"n{k}"] += 1
                gains[code] = initial - long_loss
                stats[f"gain{k}"] += gains[code]
                stats[f"next{k}"] += short - one
            for (_, _, x), (_, _, y) in combinations(opts, 2):
                both = initial - test(x, y)[0]
                stats["pairs"] += 1
                stats["nonadditive"] += int(both != gains[x] + gains[y])
                stats["joint_only"] += int(both > 0 and max(gains[x], gains[y]) <= 0)
    return stats, cost, direct


def fit():
    stats, cost, direct = Counter(), Counter(), Counter()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for s, c, d in pool.map(training_seed, range(540000, 540016)):
            stats.update(s)
            cost.update(c)
            direct.update(d)

    def rank(key):
        order = sorted(range(4), key=lambda k: -stats[f"{key}{k}"] / max(1, stats[f"n{k}"]))
        return PRIORITIES.index(tuple(order))

    chosen = dict(learned=rank("gain"), short=rank("next"),
                  direct=min(range(24), key=lambda j: direct[str(j)]), fixed=0)
    return dict(supplier=stats, costs=cost, direct_losses=direct, permutation_id=chosen)


if __name__ == "__main__":
    model = fit()
    body = json.dumps(model, indent=2, sort_keys=True) + "\n"
    MODEL.write_text(body, encoding="utf-8", newline="\n")
    print(body)
