"""Reproduce the rigidity certificate using integer arithmetic only.

No model fitting or trajectory sampling. Counts all maximizers in the layered
class at the native budgets, including ties at the final marginal allocation.
"""
from collections import defaultdict
from itertools import combinations
import json
from math import comb
from pathlib import Path


OUT = Path(__file__).parent / "results"


def ranks(n):
    """Direct enumeration of the unnormalized conditional mass by count."""
    result = []
    for t in range(2*n-1):
        inputs = []
        for v in (0, 1):
            counts = [(comb(t, x)*comb(2*n-t-1, n-x-v), x)
                      for x in range(t+1) if 0 <= n-x-v <= 2*n-t-1]
            counts.sort(reverse=True)
            assert all(a[0] > b[0] > 0 for a, b in zip(counts, counts[1:]))
            inputs.append(counts)
        assert [m for m, x in inputs[0]] == [m for m, x in inputs[1]]
        result.append(inputs)
    return result


def all_best(n, budget, order):
    """Occupy all strictly better increments, then enumerate cutoff ties."""
    entries = [(2*gain, t, j) for t, pair in enumerate(order)
               for j, (gain, _) in enumerate(pair[0], 1) if j > 1]
    required = budget-len(order)
    assert 0 < required < len(entries)
    cutoff = sorted(entries, reverse=True)[required-1][0]
    locked = [(t, j) for gain, t, j in entries if gain > cutoff]
    ties = [(t, j) for gain, t, j in entries if gain == cutoff]
    take = required - len(locked)
    optima = []
    for chosen in combinations(ties, take):
        w = [1]*len(order)
        for t, j in locked + list(chosen):
            w[t] += 1
        assert sum(w) == budget
        hits, perfect, expansion = answer_sets(n, order, w)
        optima.append(dict(added=chosen, widths=w, correct=hits, perfect=perfect,
                           expansion=expansion))
    return dict(strictly_better=len(locked), cutoff=cutoff, ties=ties,
                take=take, optima=optima)


def answer_sets(n, order, w):
    # Attaining the bound forces success exactly on the top w[t] counts
    # for each value. Count paths staying inside these sets for every step.
    live, total, witness = {0: 1}, 0, None
    for t, width in enumerate(w):
        following = defaultdict(int)
        for v in (0, 1):
            for mass, x in order[t][v][:width]:
                total += mass
                following[x+v] += live.get(x, 0)
        live = following
        # With values (1, 0) across this cut, all of the next winners can
        # follow a 1. A feedback-blind controller lacks a distinct answer.
        if witness is None and t and width > w[t-1]:
            counts = [x for mass, x in order[t][0][:width]]
            if all(1 <= x <= t for x in counts):
                witness = dict(t=t-1, before=w[t-1], required=sorted(counts))
    # Just one value remains and its color is determined by the prefix.
    return total, sum(live.values()), witness


def certificate(n=26):
    order = ranks(n)
    data = {}
    for bits in (7, 8, 9):
        record = all_best(n, 1 << bits, order)
        outcomes = record['optima']
        assert len(outcomes) == 2
        assert len({(o['correct'], o['perfect']) for o in outcomes}) == 1
        assert all(o['expansion'] for o in outcomes)
        data[str(bits)] = record
    return dict(decks=comb(2*n, n), bits=data)


if __name__ == '__main__':
    report = certificate()
    ref = json.loads((OUT / 'reentry.json').read_text(encoding='utf8'))
    for bits, row in report['bits'].items():
        c = ref['scores'][bits]['construct']
        assert all((opt['correct'], opt['perfect']) == (c['correct'], c['perfect'])
                   for opt in row['optima'])
        print(bits, row['ties'], c['perfect'], row['optima'][0]['expansion'])
    (OUT / 'tradeoff.json').write_text(json.dumps(report, indent=2)+'\n',
                                       encoding='utf8', newline='\n')
