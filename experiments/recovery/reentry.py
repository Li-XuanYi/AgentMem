"""Construct optimal layered controllers by covering the next relevant counts.

NO optimization over policies is needed for construct(). PGI is imported only
to restore the preregistered comparison controllers for native evaluation.
"""
from functools import cache
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from .machine import initialize, improve, pack, policy_score, totals
from .widths import ceiling, schedules

OUT = Path(__file__).parent / 'results'


def rank_mass(n, t, j):
    """Unnormalized score of rank j (one-based), summed over both values."""
    a, b = (t+1-j)//2, (2*n-t-j)//2
    if min(a, b) < 0:
        return 0
    return 2*comb(t, a)*comb(2*n-t-1, b)


@cache
def increments(n):
    # Ignore unused slots having identically zero marginal gain.
    return tuple(sorted(((-rank_mass(n, t, j), t)
                         for t in range(2*n-1)
                         for j in range(2, min(t+1, 2*n-t)+1))))


def allocate(n, capacity):
    widths = [1]*(2*n-1)
    if n < 1 or capacity < len(widths):
        raise ValueError('Each stage requires at least one live code')
    for _, t in increments(n)[:capacity-len(widths)]:
        widths[t] += 1
    return widths


def band(t, k, v):
    """Pre-event counts that receive credit when the current value is v."""
    start = (t+2-k-v)//2
    return range(start, start+k)


@cache
def layer(n, t, k, j):
    """Make one lookup table. j=0 denotes the terminal boundary."""
    assert 1 <= k <= min(t+1, 2*n-t) and 0 <= j <= k+1
    table = np.empty((k, 2, 3), dtype=np.int64)
    if j:
        relevant = set(band(t+1, j, 0)) | set(band(t+1, j, 1))
    else:
        relevant = set()
    for v in (0, 1):
        targets = band(t, k, v)
        missed = relevant - {x+v for x in targets}
        residues = {x % j for x in missed}
        assert len(residues) <= 1
        default = next(iter(residues), 0)
        for x in targets:
            new = x+v
            assert 0 <= new <= n and 0 <= t+1-new <= n
            # Even after a wrong answer, only one successor is required,
            # independent of the old code and the actual unobserved count.
            table[x % k, v] = (new, new % j if j else 0, default)
    table.flags.writeable = False
    return table


def construct(n, capacity):
    w = allocate(n, capacity)
    return [layer(n, t, k, j) for t, (k, j) in enumerate(zip(w, w[1:]+[0]))]


def exhaustive(n, graph):
    """Direct replay on every balanced value string, independent of the DP."""
    total = 0
    for ones in combinations(range(2*n), n):
        z = x = 0
        for t, cell in enumerate(graph):
            v = int(t in ones)
            a, yes, no = cell[z, v]
            hit = a == x+v
            assert hit == (x in band(t, len(cell), v))
            # Query zero is the complementary answer, with the same reward.
            assert hit == (t+1-a == t+1-x-v)
            z = int(yes if hit else no)
            x += v
            total += int(hit)
    return total


def check(n):
    cases = 0
    count = 0
    for cap in range(2*n-1, n*(n+1)):
        g = construct(n, cap)
        w = list(map(len, g))
        assert sum(w) == cap
        score = ceiling(n, w)
        assert policy_score(n, g) == score
        if n <= 5:
            assert exhaustive(n, g) == score
            count += comb(2*n, n)
        cases += 1
    assert allocate(n, n*(n+1)+100) == w
    assert score == comb(2*n, n)*(2*n-1)
    for t in range(2*n-1):
        for v in (0, 1):
            masses = {x: comb(t, x)*comb(2*n-1-t, n-v-x)
                      for x in range(max(0, t-n), min(n, t)+1)
                      if 0 <= n-v-x <= 2*n-1-t}
            keys = sorted(masses, key=lambda x: -masses[x])
            for j, x in enumerate(keys, 1):
                assert 2*masses[x] == rank_mass(n, t, j)
                assert set(keys[:j]) == set(band(t, j, v))
    return dict(n=n, budgets=cases, brute_value_sequences=count)


def restore(n, bits):
    """Recover exactly the registered baselines from the first study."""
    from .exchange import Edit, apply
    ref = json.loads((OUT / f'population_{bits}.json').read_text(encoding='utf8'))
    names = schedules(n, bits)
    base = improve(n, initialize(n, names[ref['feedback']['chosen']]))[0]
    long = base
    edits = ref['feedback']['methods']['long']
    if edits['winner']:
        for label in ('merge', 'split'):
            data = dict(edits[label])
            data['rows'] = tuple(np.array(a, dtype=np.int64) for a in data['rows'])
            long = apply(long, Edit(**data))
    restarts = []
    for seed in (None, 31, 32, 33):
        rng = None if seed is None else np.random.default_rng(seed)
        restarts.append(improve(n, initialize(n, list(map(len, long)), rng)))
    restart = max(restarts, key=lambda p: p[1][-1])[0]
    baseline = dict(modulo=initialize(n, names['modulo']), base=base, long=long,
                    restart=restart)
    for k, g in baseline.items():
        assert totals(n, g) == ref['metrics'][k]
    return baseline


def freeze(bits):
    n = 26
    graph = construct(n, 1 << bits)
    baseline = restore(n, bits)
    forced = [a.copy() for a in graph]
    for a in forced:
        a[:, :, 2] = a[:, :, 1]
    group = dict(construct=graph, forced=forced, **baseline)
    metrics = {k: totals(n, g) for k, g in group.items()}
    tables = {k: pack(g, bits) for k, g in group.items()}
    if bits == 8:
        existing = json.loads((OUT / 'frozen.json').read_text())['machines']
        for k in baseline:
            assert tables[k] == existing[k]
    optimal = ceiling(n, schedules(n, bits)['mass'])
    assert metrics['construct']['correct'] == optimal
    assert metrics['forced']['perfect'] == metrics['construct']['perfect']
    (OUT / f'construct_{bits}.json').write_text(
        json.dumps(dict(bits=bits, machines=tables), separators=(',', ':'))+'\n',
        encoding='utf8', newline='\n')
    return metrics


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    checks = [check(n) for n in range(1, 27)]
    scores = {str(bits): freeze(bits) for bits in (7, 8, 9)}
    (OUT / 'reentry.json').write_text(
        json.dumps(dict(checks=checks, scores=scores), indent=2)+'\n',
        encoding='utf8', newline='\n')
    print('budgets', sum(row['budgets'] for row in checks),
          'brute', sum(row['brute_value_sequences'] for row in checks))
    for b, rows in scores.items():
        for name, row in rows.items():
            print(b, name, row['mean_return'], row['perfect_rate'])


if __name__ == '__main__':
    main()
