"""Recompute capacity, overflow, first errors and held-out counts from the archive."""
import csv
import json
from math import comb
from pathlib import Path
import unittest

from experiments.recovery.blind import adjacent, check_tiny, suffix_table
from experiments.recovery.tradeoff import certificate
from experiments.recovery.widths import ceiling, schedules

OUT = Path(__file__).resolve().parents[1] / 'experiments' / 'recovery' / 'results'


def read(name):
    return json.loads((OUT / (name+'.json')).read_text(encoding='utf8'))


def run_table(table):
    # Independent forward counts on the serialized deployment interface.
    # All queries have the same correctness bit by complementarity.
    mass = {(0, 0): (1, 1)}
    correct = 0
    for t in range(51):
        nxt = {}
        for (state, x), (freq, clean) in mass.items():
            for v in (0, 1):
                y = x+v
                if y > 26 or t+1-y > 26:
                    continue
                a0, a1, yes, no = table[state][v]
                if a0+a1 != t+1:
                    raise AssertionError('non-complementary answers')
                ok = a1 == y
                dest = (yes if ok else no, y)
                f, c = nxt.get(dest, (0, 0))
                nxt[dest] = (f+freq, c+clean*ok)
                if ok:
                    correct += freq*comb(51-t, 26-y)
        mass = nxt
    return correct, sum(c for _, c in mass.values())


class Recovery(unittest.TestCase):
    def test_shape_and_rigidity(self):
        exact = read('tradeoff')
        self.assertEqual(json.loads(json.dumps(certificate())), exact)
        self.assertEqual(exact['decks'], comb(52, 26))
        for b, rows in exact['bits'].items():
            cap = ceiling(26, schedules(26, int(b))['mass'])
            for opt in rows['optima']:
                self.assertEqual(sum(opt['widths']), 1 << int(b))
                self.assertEqual(opt['correct'], cap)
                self.assertEqual(len(opt['expansion']['required']), opt['expansion']['before']+1)
        self.assertEqual(exact['bits']['7']['optima'][0]['perfect'], 2371013392680)

    def test_blind(self):
        witness = read('blind')
        for n in (1, 2, 3, 4):
            self.assertEqual(check_tiny(n), witness['checks'][n-1])
        for row in witness['bounds']:
            upper = row['all_suffixes']['correct_upper']
            self.assertLessEqual(upper, row['adjacent']['correct_upper'])
            self.assertLess(upper, row['capacity_correct'])
            old = read('population_'+str(row['bits']))['metrics']
            self.assertLessEqual(old['no_exchange']['correct'], upper)
        small = suffix_table(3)
        self.assertEqual(adjacent(small, 5, 20)[0], 100)

    def test_exact_deployed_tables(self):
        results = read('reentry')
        self.assertEqual(sum(x['budgets'] for x in results['checks']), 5876)
        for b, ref in results['scores'].items():
            tables = read('construct_'+b)['machines']
            for name, table in tables.items():
                self.assertEqual(len(table), 1 << int(b))
                self.assertEqual(run_table(table), (ref[name]['correct'], ref[name]['perfect']))
            self.assertEqual(ref['construct']['perfect'], ref['forced']['perfect'])
            start = 0
            for width in ref['construct']['widths']:
                for v in (0, 1):
                    self.assertEqual(len({r[v][3] for r in tables['construct'][start:start+width]}), 1)
                start += width
        self.assertLess(results['scores']['7']['construct']['perfect'],
                        results['scores']['7']['long']['perfect'])

    def test_native_archive(self):
        with (OUT / 'reentry_native.csv').open(encoding='utf8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(sorted(int(r['seed']) for r in rows), list(range(620000, 624096)))
        for b, data in read('reentry_native')['budgets'].items():
            prefix = 'b'+b+'_'
            get = lambda k: [int(r[prefix+k]) for r in rows]
            first = get('construct_first_error')
            self.assertEqual(first, get('forced_first_error'))
            for name, info in data['machines'].items():
                counts = get(name+'_correct')
                errors = get(name+'_first_error')
                self.assertEqual(sum(counts), info['correct'])
                self.assertEqual(errors.count(0), info['perfect'])
                self.assertEqual(errors.count(0), counts.count(51))
                self.assertAlmostEqual(2*sum(counts)/(51*4096)-1, info['mean_return'])
                if name != 'construct':
                    diff = data['paired'][name]
                    self.assertEqual(diff['fixed'], sum(not a and bool(e)
                                                      for a, e in zip(first, errors)))
                    self.assertEqual(diff['broken'], sum(bool(a) and not e
                                                       for a, e in zip(first, errors)))

    def test_failed_primary(self):
        native = read('native')
        tables = read('frozen')['machines']
        for k in ('base', 'one', 'random'):
            self.assertEqual(tables['long'], tables[k])
            self.assertEqual(native['paired'][k]['ties'], 4096)
            self.assertEqual(native['paired'][k]['p_holm'], 1)
        for b in (7, 8, 9):
            data = read('population_'+str(b))
            self.assertEqual(data['metrics']['long']['correct'], data['metrics']['one']['correct'])
            for control in data['feedback']['methods'].values():
                self.assertEqual(control['evaluations'], 64)
