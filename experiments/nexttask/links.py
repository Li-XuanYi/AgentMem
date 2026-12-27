"""Secondary experiment. Change the assignment of feedback, not its volume.

Requires repeatable attempts for the same task and independently scoreable
outcomes. This does NOT recover suppressed bits from the fixed pilot.
"""

from collections import Counter, defaultdict
from itertools import combinations, groupby, product
import json
from pathlib import Path
import random
import statistics

from .learn import Machine, motifs
from .tau import avg, intervals, pairs, summarize


def schedule(m, mode, rng):
    """Retain one label per randomized training pair.

    Each draw (i,j,a) binds primary i to backup j and reveals arm a only.
    """
    if m < 2 or m % 2:
        raise ValueError("requires an even number of at least two pairs")
    if mode == "original":
        return [(i, i, rng.randrange(2)) for i in range(m)]
    ids = list(range(m))
    rng.shuffle(ids)
    first = ids[:m//2]
    if mode == "aligned":
        second = first[:]
    elif mode == "spread":
        second = rng.sample(range(m), m//2)
    elif mode == "apart":
        second = ids[m//2:]
    else:
        raise ValueError(mode)
    unseen = sorted(set(ids)-set(second))
    rng.shuffle(unseen)
    rng.shuffle(second)
    partners = unseen+second
    return [(i, j, int(k >= m//2)) for k, (i, j) in enumerate(zip(ids, partners))]


def reveal(observations, assignment):
    """The evaluator knows potential outcomes. The returned packet has m bits."""
    return [(i, j, a, observations[(i, j)[a]].outcomes[a]) for i, j, a in assignment]


def join(events, packet):
    x, y = {}, {}
    for i, j, arm, label in packet:
        (x if not arm else y)[j if arm else i] = label
    return [(events[i], x[i], y[i]) for i in sorted(x.keys() & y.keys())]


def meter(m, mode):
    if mode == "original":
        return [[(0 if i == j else .25) for j in range(m)] for i in range(m)]
    seen = [[0]*m for _ in range(m)]
    k = 0
    for a in combinations(range(m), m//2):
        for b in combinations(range(m), m//2):
            if mode == "aligned" and a != b:
                continue
            if mode == "apart" and set(a) & set(b):
                continue
            k += 1
            for i, j in product(a, b):
                seen[i][j] += 1
    return [[x/k for x in row] for row in seen]


def all_links(rows, selector):
    """All prospective corrections or regressions from retained outcomes only."""
    repaired = broken = 0
    for x, a, b in rows:
        if selector(x):
            repaired += int(a < b)
            broken += int(a > b)
    return repaired, broken


def feature_set(events):
    return {(events[-1], ())} | {(events[-1], w) for w in motifs(events)}


def proposals(rows):
    """Only disagreements between jointly visible outcomes create candidates."""
    counts = defaultdict(Counter)
    for x, a, b in rows:
        if a == b:
            continue
        for key in feature_set(x):
            counts[key]["fixed" if b > a else "lost"] += 1
    best = {}
    for (tail, w), hits in counts.items():
        v = hits["fixed"]-hits["lost"]
        key = (v, -hits["lost"], -len(w), w)
        if v > 0 and key > best.get(tail, ()):
            best[tail] = key
    return {k: row[-1] for k, row in best.items()}


def verify(targets, rows):
    """The monitor is frozen before any of the confirmation labels are read."""
    ok = Counter()
    bad = Counter()
    for x, a, b in rows:
        k = x[-1]
        if k not in targets or (k, targets[k]) not in feature_set(x):
            continue
        ok[k] += a < b
        bad[k] += a > b
    # A heuristic, not a population safety guarantee.
    return {k: w for k, w in targets.items() if ok[k] and not bad[k]}


def compile_gate(targets):
    late = [k for k, w in targets.items() if not w]
    rules = {k: (w, True) for k, w in targets.items() if w}
    return Machine.restore(Machine(late, rules).packet())


def outcomes(data, ids, mode, seed):
    rows = []
    for i in ids:
        batch = data[i]
        instruction = schedule(len(batch), mode, random.Random(seed*10000+i))
        packet = reveal(batch, instruction)
        rows.extend(join([x.events for x in batch], packet))
    return rows


def crossfit(samples, seeds):
    groups = {i: list(g) for i, g in groupby(samples, key=lambda x: x.task)}
    summary = defaultdict(lambda: defaultdict(Counter))
    stats = Counter()
    example = None
    for seed in seeds:
        for fold in range(5):
            stats["fits"] += 1
            train = sorted(i for i in groups if i % 5 != fold)
            rng = random.Random(1000*seed+fold)
            rng.shuffle(train)
            mid = len(train)//2
            programs = {}
            for mode in ("aligned", "spread"):
                rows = outcomes(groups, train[:mid], mode, seed)
                h = proposals(rows)
                control = outcomes(groups, train[mid:], mode, seed)
                keep = verify(h, control)
                programs[mode] = compile_gate(keep)
                if mode == "aligned":
                    programs["unchecked"] = compile_gate(h)
                    programs["tail"] = compile_gate(verify(
                        {k: () for k in h}, control))
                    stats.update(candidates=len(h), accepted=len(keep),
                                 with_history=sum(bool(w) for w in keep.values()))
                    if example is None and any(keep.values()):
                        example = dict(fold=fold, seed=seed, tests=keep)
            for i in sorted(groups):
                if i % 5 != fold:
                    continue
                for x in groups[i]:
                    for k in ("off", *programs):
                        a = 0 if k == "off" else programs[k].run(x.events)
                        old, y = x.outcomes[0], x.outcomes[a]
                        summary[i][k].update(n=1, ok=y, switched=a, repaired=int(y > old),
                                             broken=int(y < old), calls=x.costs[0]+a*x.costs[1])
    return summary, stats, example


def joint_rate(samples):
    """Check recovery in expectation on all fixed pairs with finite outcomes."""
    rates = {}
    groups = [list(g) for _, g in groupby(samples, key=lambda x: x.task)]
    m = len(groups[0])
    if any(len(g) != m for g in groups):
        raise ValueError("trial count")
    # A fixed pre-feedback monitor, independent of the schedules.
    def gate(x):
        return any(t.startswith("-") for t in x)
    full = [(x.events, *x.outcomes) for x in samples]
    truth = all_links(full, gate)
    for mode in ("original", "spread", "aligned"):
        pi = meter(m, mode)[0][0]
        if not pi:
            rates[mode] = None
            continue
        # Exact average over all possible selected index sets per task.
        total = [0., 0.]
        for g in groups:
            sets = list(combinations(range(m), m//2))
            options = [(a, b) for a in sets for b in sets if mode == "spread" or a == b]
            for a, b in options:
                linked = [(g[i].events, *g[i].outcomes) for i in set(a) & set(b)]
                for j, v in enumerate(all_links(linked, gate)):
                    total[j] += v/pi/len(options)
        if any(abs(x-y) > 1e-8 for x, y in zip(total, truth)):
            raise AssertionError("wrong inclusion weights")
        rates[mode] = [round(x, 8) for x in total]
    return dict(m=m, truth=truth, expected=rates)


def run(root, seeds=range(16)):
    report = {}
    joined = defaultdict(lambda: defaultdict(dict))
    for d in ("airline", "retail"):
        for family in ("gpt-4o", "sonnet-35-new"):
            name = family+"-"+d
            data = pairs(root, name)
            per, counts, example = crossfit(data, seeds)
            report[name] = dict(check=joint_rate(data), stats=counts,
                                program_example=example, scores=summarize(per))
            for task, vals in per.items():
                for method, row in vals.items():
                    k = "learned" if method == "aligned" else method
                    joined[d][task].setdefault(k, []).append(avg([row]))
    combined = defaultdict(dict)
    for d, tasks in joined.items():
        for task, records in tasks.items():
            combined[d][task] = {method: {k: statistics.mean(r[k] for r in rows)
                                           for k in rows[0]} for method, rows in records.items()}
    all_tasks = [s for domain in combined.values() for s in domain.values()]
    report["aggregate"] = {method: {k: round(statistics.mean(row[method][k] for row in all_tasks), 6)
                                    for k in all_tasks[0][method]} for method in all_tasks[0]}
    report["paired_intervals"] = intervals(combined)
    return report


if __name__ == "__main__":
    import sys
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True))
