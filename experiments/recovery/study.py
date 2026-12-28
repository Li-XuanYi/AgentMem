"""Run the registered search, freeze native controllers, then score separately."""
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

from .exchange import search
from .machine import improve, initialize, metric, pack, policy_score, totals
from .widths import ceiling, schedules

OUT = Path(__file__).parent / 'results'
N = 26


def write(name, data):
    OUT.mkdir(exist_ok=True)
    body = json.dumps(data, indent=None if name == 'frozen' else 2)
    (OUT / (name+'.json')).write_text(body+'\n', encoding='utf8', newline='\n')


def fit(bits, feedback):
    shapes = schedules(N, bits)
    sources, details = {}, {}
    for k, w in shapes.items():
        seed = initialize(N, w)
        value = policy_score(N, seed)
        bound = ceiling(N, w)
        assert value <= bound
        if k == 'modulo':
            assert value == bound
            continue
        g, scores = improve(N, seed, feedback=feedback)
        assert scores[-1] <= bound
        sources[k] = g
        details[k] = dict(cap=bound, trajectory=scores, **totals(N, g))
    name = max(sources, key=lambda k: details[k]['correct'])
    base = sources[name]
    variants, log = search(N, base, feedback)
    log.update(chosen=name, initial=details)
    variants['base'] = base
    variants['more'] = improve(N, base, feedback=feedback)[0]
    return variants, log


def experiment(bits):
    graphs, log = fit(bits, True)
    blind, info = fit(bits, False)
    graphs['nofeedback'] = blind['base']
    graphs['no_exchange'] = blind['long']
    graphs['modulo'] = initialize(N, schedules(N, bits)['modulo'])
    forced = [a.copy() for a in graphs['long']]
    for a in forced:
        a[:, :, 2] = a[:, :, 1]
    graphs['forced'] = forced
    widths = list(map(len, graphs['long']))
    restarts = []
    for seed in (None, 31, 32, 33):
        rng = None if seed is None else np.random.default_rng(seed)
        fresh = initialize(N, widths, rng)
        g, path = improve(N, fresh)
        restarts.append((g, path))
    graphs['restart'] = max(restarts, key=lambda p: p[1][-1])[0]
    bound = ceiling(N, schedules(N, bits)['mass'])
    stats = {k: totals(N, g) for k, g in graphs.items()}
    for k, data in stats.items():
        assert data['correct'] <= ceiling(N, data['widths']) <= bound
        assert data['states'] <= 2**bits
    assert stats['long']['perfect'] == stats['forced']['perfect']
    result = dict(bits=bits, decks=comb(2*N, N), relaxed_correct=bound,
                  relaxed_return=metric(N, bound), metrics=stats, feedback=log, blind=info,
                  restart_paths=[path for _, path in restarts],
                  full_count=totals(N, initialize(N, schedules(N, 10)['modulo'])))
    assert result['full_count']['mean_return'] == 1
    write(f'population_{bits}', result)
    if bits == 8:
        write('frozen', dict(bits=8, machines={k: pack(g, bits) for k, g in graphs.items()}))
    for k in stats:
        print(bits, k, stats[k]['mean_return'], stats[k]['perfect_rate'], flush=True)
    print('ceiling', metric(N, bound), 'long gain', log['methods']['long']['gain'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    for budget in (map(int, sys.argv[1:]) if sys.argv[1:] else (8, 7, 9)):
        experiment(budget)
