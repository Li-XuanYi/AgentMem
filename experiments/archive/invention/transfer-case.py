"""Read-only reconciliation stress test. Run with Python 3.10+, no packages."""
from collections import defaultdict
from csv import DictReader
from datetime import date
from io import StringIO
from itertools import combinations
import json
from math import prod, log, sqrt
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean, stdev

SEEDS = [183, 327, 495, 643, 891]
TRAIN, VALID, TEST = 384, 512, 3000
SUPPORTS = [subset + (2,) for n in range(3) for subset in combinations((0, 1), n)]
FAMILIES = {
    'single': [('joint', (2,))],
    'joint': [('joint', subset) for subset in SUPPORTS],
    'direct_full': [('direct', (0, 1, 2))],
    'direct_search': [('direct', subset) for subset in SUPPORTS],
}
DB = sqlite3.connect(':memory:')
DB.execute('pragma query_only=on')
QUERY = """
with prices(d,sku,cents) as (values {placeholders}),
     sales(d,sku,qty) as (values {placeholders})
select coalesce(sum(p.cents*s.qty),0) from prices p join sales s using(d,sku)
where p.d <= ?
"""


def sign(rng):
    return rng.choice((-1, 1))


def render(d, order):
    a, b = (d.day, d.month) if order == 1 else (d.month, d.day)
    return f'{a:02}/{b:02}/{d.year}'


def parse(raw, order):
    a, b, y = map(int, raw.split('/'))
    try:
        return date(y, b, a) if order == 1 else date(y, a, b)
    except ValueError:
        return None


def export(rows, order, rng):
    header = render(date(2025, 12, rng.randint(13, 28)), order)
    rng.shuffle(rows)
    raw = ['exported,' + header, 'day,sku,value']
    raw.extend(f'{render(d, order)},{sku},{v}' for d, sku, v in rows)
    stream = StringIO('\n'.join(raw))
    return stream.readline().strip().split(',')[1], list(DictReader(stream))


def reconcile(left, right, actions, cutoff):
    params = []
    for rows, order in ((left, actions[0]), (right, actions[2])):
        for row in rows:
            d = parse(row['day'], order)
            sku = row['sku'].strip() if actions[1] == 1 else row['sku']
            params.extend((d.isoformat() if d else None, sku, int(row['value'])))
    statement = QUERY.format(placeholders=','.join(['(?,?,?)'] * len(left)))
    return DB.execute(statement, [*params, cutoff.isoformat()]).fetchone()[0]


def episode(rng, quarter, audit):
    cutoff = date(2025, 3 if quarter else 12, 31)
    # Truth is the ledger, calculated independently of file formats and SQL.
    dates = rng.sample([date(2025, m, d) for m in range(1, 13)
                        for d in range(1, 13)], 7)
    if rng.random() < .2:
        dates[-1] = date(2025, rng.randint(1, 12), rng.randint(13, 28))
    pad = rng.random() < .3
    prices, sales, truth = [], [], 0
    for d in dates:
        sku = rng.choice(('A', 'B', 'C'))
        price, qty = rng.randint(10, 999), rng.randint(1, 12)
        prices.append((d, sku, price))
        sales.append((d, sku + (' ' if pad else ''), qty))
        if d <= cutoff:
            truth += price * qty
    h1, left = export(prices, sign(rng), rng)
    h2, right = export(sales, sign(rng), rng)
    attempts = tuple(sign(rng) for _ in range(3))
    actual = tuple(sign(rng) for _ in range(3))
    # Probe only headers and the first sales SKU. No labels or totals.
    code = right[0]['sku']
    probe = code.strip() if attempts[1] == 1 else code
    z = (int(parse(h1, attempts[0]) is not None), int(probe == probe.strip()),
         int(parse(h2, attempts[2]) is not None))
    s = tuple(x*y for x, y in zip(attempts, actual))
    y = int(reconcile(left, right, actual, cutoff) == truth)
    if not audit:
        return z, s, y
    # Only after freezing all models do we evaluate both possible last actions.
    other = int(reconcile(left, right, (*actual[:2], -actual[2]), cutoff) == truth)
    return z, s, y, other


def features(z, s, family, subset):
    key = tuple(z[i] for i in subset)
    if family == 'direct':
        return key + tuple(s[i] for i in subset[:-1]), 1
    return key, prod(s[i] for i in subset[:-1])


def fit(train, candidate):
    scores = defaultdict(int)
    for z, s, y in train:
        key, multiplier = features(z, s, *candidate)
        scores[key] += (2*y-1) * s[2] * multiplier

    def choose(z, s):
        key, multiplier = features(z, s, *candidate)
        return multiplier * (1 if scores.get(key, 0) >= 0 else -1)
    return choose


def estimate(rows, policy):
    return mean((y-.5)*s[2]*policy(z, s) for z, s, y in rows)


def evaluate(rows, policy):
    if policy is None:
        return dict(gain=0., moment=0.)
    gains, moments = [], []
    for z, s, y, other in rows:
        decision = policy(z, s)
        gains.append((y-other)*s[2]*decision/2)
        moments.append((y-.5)*s[2]*decision)
    return dict(gain=mean(gains), moment=mean(moments))


def run(seed, quarter):
    rng = Random(seed)
    train = [episode(rng, quarter, False) for _ in range(TRAIN)]
    valid = [episode(rng, quarter, False) for _ in range(VALID)]
    bank = {}
    for candidate in sorted(set(sum(FAMILIES.values(), []))):
        policy = fit(train, candidate)
        bank[candidate] = (estimate(valid, policy), policy)
    # One-sided union bound over all unique policies in this run.
    threshold = sqrt(log(len(bank)/.05)/(2*VALID))
    selected = {}
    for name, choices in FAMILIES.items():
        best = max(choices, key=lambda candidate: bank[candidate][0])
        value, policy = bank[best]
        selected[name] = (best[1], value, policy if value > threshold else None)
    test = [episode(rng, quarter, True) for _ in range(TEST)]
    base = mean((y+other)/2 for _, _, y, other in test)
    result = dict(seed=seed, baseline=base, threshold=threshold, models={})
    for name, (subset, value, policy) in selected.items():
        scores = evaluate(test, policy)
        result['models'][name] = dict(best=subset, accepted=policy is not None,
                                      validation=value, success=base+scores['gain'], **scores)
    return result


def summarize(runs):
    summary = dict(baseline=mean(r['baseline'] for r in runs))
    for name in FAMILIES:
        rows = [r['models'][name] for r in runs]
        summary[name] = {k: mean(row[k] for row in rows)
                         for k in ('success', 'gain', 'moment', 'accepted')}
        summary[name]['sd_gain'] = stdev(row['gain'] for row in rows)
    return summary


if __name__ == '__main__':
    output = dict(train=TRAIN, validation=VALID, test=TEST, seeds=SEEDS,
                  sqlite=sqlite3.sqlite_version)
    for task, quarter in [('annual', False), ('quarter', True)]:
        runs = [run(seed, quarter) for seed in SEEDS]
        output[task] = dict(summary=summarize(runs), runs=runs)
        print(task, output[task]['summary'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(output, indent=2)+'\n',
                                                  encoding='utf-8')
