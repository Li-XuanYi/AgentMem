"""Connect independent noisy pilots to lease scheduling and online trials."""

from random import Random
from math import sqrt, prod
from itertools import product
import json

from .lift import F, kernel, plan
from .loans import compile_lease, schedule
from .study import carrier, emit, learn, sign


def infer(table, spacing):
    """Reject interactions that need more than a single sign accumulator."""
    base = table[0]
    d = len(table).bit_length()-1
    mask = sum((base != table[1 << j]) << j for j in range(d))
    if any(base*sign(mask, x) != g for x, g in enumerate(table)):
        raise ValueError("nonseparable effect requires a different compiler")
    flags = [False]*(d*spacing)
    for j in range(d):
        flags[(j+1)*spacing-1] = bool(mask & (1 << j))
    return base, tuple(flags), max(1, mask.bit_length()*spacing)


def trial(rng, stay, m, spec, config, a, x, spacing=2):
    """Simulate every public transition. Only state and child survive each step."""
    base, flags, last = spec
    state, child = 0, a*base
    for t, dest in enumerate(config.path[1:], 1):
        if flags[t-1] and (x >> (t//spacing-1)) & 1:
            child = -child
        old = state
        if rng.random() >= stay:
            state = (state + rng.randrange(1, m)) % m
        if state != dest:
            child = 0
        elif t < config.last:
            if old != config.path[t-1]:
                child = rng.choice((-1, 1))
        elif t >= last and child != 1:
            child = -1
    pos, neg = config.score()
    return float(pos if child == 1 else neg if child == -1 else 0)


def controls(jobs, offers):
    """Compare all non-idling uses of the same resource at each eligible tick."""
    options = {}
    costs = {}
    for i, (offset, chain, last, weight) in enumerate(jobs):
        costs[i] = [weight*plan(chain, start).moment for start in range(1, last+1)]
        for t in range(1, last):
            options.setdefault(t+offset, []).append(i)

    def objective(slots):
        value = 0
        for i, (offset, _, last, _) in enumerate(jobs):
            begin = last-1
            while begin and slots.get(offset+begin) == i:
                begin -= 1
            value += costs[i][begin]
        return value

    selected = {t: offer.task for offer in offers for t in range(offer.start, offer.end+1)}
    # Fill any remaining slots without displacing useful intervals.
    fixed = {t: min(ids) for t, ids in options.items()}
    all_costs = [objective(dict(zip(options, choice))) for choice in product(*options.values())]
    optimum = min(all_costs)
    assert objective({**fixed, **selected}) == optimum
    return dict(slots=len(options), schedules=len(all_costs),
                fixed_priority=float(objective(fixed)),
                uniform_mean=float(sum(all_costs)/len(all_costs)),
                best=float(optimum), worst=float(max(all_costs)),
                best_count=all_costs.count(optimum),
                direct_signed=float(sum(job[-1] for job in jobs)),
                permanent_loss_flag=float(sum(w/prod(step[0][0] for step in chain)
                                              for _, chain, _, w in jobs)))


def deadline_sweep():
    """All nonempty critical cue positions for four overlapping tasks."""
    rows = []
    for prob in (F(1, 2), F(3, 4), F(9, 10)):
        chain = [kernel(3, prob)]*6
        costs = [plan(chain, t).moment for t in range(1, 7)]
        # Enumerate each non-idling assignment independently of schedule().
        reports = []
        for ends in product((2, 4, 6), repeat=4):
            choices = {}
            for i, last in enumerate(ends):
                for tick in range(i+1, i+last):
                    choices.setdefault(tick, []).append(i)
            values = []
            for assignment in product(*choices.values()):
                actual = dict(zip(choices, assignment))
                moment = 0
                for i, last in enumerate(ends):
                    s = last - 1
                    while s and actual.get(i+s) == i:
                        s -= 1
                    moment += costs[s]
                values.append(moment)
            reports.append((min(values), values[0], sum(values)/len(values)))
        rows.append(dict(stay=float(prob), worlds=len(reports),
                         beats_priority=sum(x < y for x, y, _ in reports),
                         mean_best=float(sum(v[0] for v in reports)/len(reports)),
                         mean_priority=float(sum(v[1] for v in reports)/len(reports)),
                         mean_uniform=float(sum(v[2] for v in reports)/len(reports))))
    return rows


def run(pilot_count=12000, holdout=30000):
    rng = Random(71)
    m, p = 3, F(3, 4)
    chain = [kernel(m, p)]*6
    # Truth is available only to the generator. Four previously unseen
    # validation streams are distinct from all of the pilot records.
    truth = [3, 4, 5, 2]
    offsets = [0, 1, 2, 3]

    def draw(j):
        a = rng.choice((-1, 1))
        x = rng.randrange(8)
        y = 1 if rng.random() < (.5 + .25*a*sign(truth[j], x)) else -1
        return a, x, y

    specs = []
    for j in range(len(truth)):
        def estimate(mask):
            total = 0
            for _ in range(pilot_count):
                a, x, y = draw(j)
                total += y*emit(carrier(mask, x, a, 3, 2, m, float(p)), rng)
            return total/pilot_count
        specs.append(infer(learn([estimate(mask) for mask in range(8)]), 2))
    jobs = [(start, chain, spec[-1], 1) for start, spec in zip(offsets, specs)]
    _, offers = schedule(jobs)
    output = []
    for j, (start, _, last, _) in enumerate(jobs):
        slots = [t-start for o in offers if o.task == j for t in range(o.start, o.end+1)]
        baseline = plan(chain, last)
        allocated = compile_lease(chain, last, slots)
        scores = []
        for cfg in (baseline, allocated):
            total = squared = 0
            for _ in range(holdout):
                a, x, y = draw(j)
                value = y*trial(rng, float(p), m, specs[j], cfg, a, x)
                total += value
                squared += value**2
            mu = total/holdout
            scores.append(dict(mean=round(mu, 5), se=round(sqrt((squared/holdout-mu**2)/holdout), 5),
                               predicted_moment=round(float(cfg.moment), 5),
                               empirical_moment=round(squared/holdout, 5)))
        output.append(dict(job=j, offset=start, last=last, lease=slots,
                           correct=specs[j] == infer([sign(truth[j], x) for x in range(8)], 2),
                           fixed=scores[0], scheduled=scores[1]))
    return dict(pilot_trials=len(jobs)*8*pilot_count, trials_per_control_per_job=holdout,
                target=.5, budgets=controls(jobs, offers), sweep=deadline_sweep(), tasks=output)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
