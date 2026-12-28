"""Counts and finite-delay witnesses. Summary statistics never drop unknown pairs."""
from collections import Counter
import json
from os.path import commonprefix
from pathlib import Path
from statistics import fmean

OUT = Path(__file__).parent / 'results'


def load(name):
    return json.loads((OUT / (name + '.json')).read_text(encoding='utf8'))


def save(name, data):
    (OUT / (name + '.json')).write_text(
        json.dumps(data, indent=2) + '\n', encoding='utf8', newline='\n')


def shared(row):
    """Only a lower bound on the length of a common optimal prefix."""
    if row['tag'] != 'positive' or row['once'] != 'zero':
        return 0
    f, s = (row['bounds'][k] for k in 'FS')
    assert f['lb'] == f['ub'] and s['lb'] == s['ub']
    return max(len(commonprefix([a, b])) for a in f['witnesses'].values()
               for b in s['witnesses'].values())


def counts(rows):
    n = len(rows)
    tags = ('positive', 'zero', 'unknown')
    assert n and all(r['tag'] in tags and r['once'] in tags for r in rows)
    by_expert = {k: dict(Counter(r['tag'] for r in rows if r['expert'] == k))
                 for k in ('flip', 'tie', 'error')}
    by_once = {k: dict(Counter(r['tag'] for r in rows if r['once'] == k)) for k in tags}
    out = dict(n=n, permanent=dict(Counter(r['tag'] for r in rows)),
               expert=by_expert, one_decision=by_once,
               exact=sum('lo' in r and r['hi'] == r['lo'] for r in rows))
    if all('lo' in r for r in rows):
        out['mean_steps'] = [fmean(r[k] for r in rows) for k in ('lo', 'hi')]
        if all(r['native_equivalent'] for r in rows):
            out['mean_reward'] = [fmean(.9*r[k]/r['horizon'] for r in rows)
                                  for k in ('lo', 'hi')]
        out['one_decision_missed_steps_lb'] = sum(
            r['lo'] for r in rows if r['once'] == 'zero')
    return out


def summarize(rows):
    assert len({r['seed'] for r in rows}) == len(rows)
    delays = [(shared(r), r['seed']) for r in rows if shared(r)]
    return dict(all=counts(rows),
                gap={k: counts([r for r in rows if r['gap'] >= int(k)])
                     for k in ('16', '32', '64')},
                # Exploratory, not registered. No maximality is claimed.
                witnessed_shared={str(k): sum(t >= k for t, _ in delays)
                                  for k in (1, 2, 4, 8, 16, 32, 64)},
                longest_witness=max(delays, default=None))


def check_tiny():
    from .audit import audit
    from .tiny import CASES, pair
    truth = load('tiny')['cases']
    assert set(truth) == set(CASES)
    checks = {}
    for name in CASES:
        a = audit(*pair(name))
        t = truth[name]
        for key, field in zip('FSJ', ('dF', 'dS', 'J')):
            bound = a['bounds'][key]
            assert bound['lb'] <= t[field] <= bound['ub']
        assert a['lo'] <= t['I'] <= a['hi']
        common = set(t['F']['first']) & set(t['S']['first'])
        assert a['once'] in ('unknown', 'zero' if common else 'positive')
        checks[name] = a
    save('tiny_bounds', checks)


def main():
    check_tiny()
    result = {k: summarize(load(k + '_bounds')) for k in ('fresh', 'retro')}
    save('summary', result)
    print(json.dumps(result['fresh']['all'], indent=2))


if __name__ == '__main__':
    main()
