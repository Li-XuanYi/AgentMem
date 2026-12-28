"""Audit the certificates and evidence tables without simulator dependencies."""
import unittest

from experiments.continuation.graph import Board, advance, geometry, interval, refine_search
from experiments.continuation.report import load, shared, summarize


class ContinuationTests(unittest.TestCase):
    def test_advance(self):
        self.assertEqual(advance(6, 7, 2), (4, 7))
        self.assertEqual(advance(6, 7, 3), (4, 4))
        self.assertEqual(advance(6, 7, 7), (0, 0))
        self.assertEqual(advance(0, 2, 2), (0, 0))

    def test_projection(self):
        # Face north for C, yet still need to visit the blue ball B in S.
        floor = {(x, y) for x in range(1, 4) for y in range(1, 4)}
        b = Board((2, 2, 0), floor, set(), {(1, 1), (3, 2), (2, 1)},
                  {(1, 1): 1, (2, 1): 2}, 2, set(), set())
        results = [refine_search(b, geometry(b), name, True).cost for name in 'FSJ']
        self.assertEqual(results, [1, 6, 7])

    def test_crossed_bounds(self):
        self.assertEqual(interval((3, 7, 13), (3, 7, 13)), (1.5, 1.5))
        self.assertEqual(interval((3, 7, 13), (5, 9, 16)), (0, 3))
        self.assertEqual(interval((3, 7, 13), (5, 9, 22)), (0, 3))
        with self.assertRaises(AssertionError):
            interval((3, 7, 9), (3, 7, 9))

    def test_gold(self):
        truth = load('tiny')['cases']
        certs = load('tiny_bounds')
        self.assertEqual(set(truth), set(certs))
        for name, cert in certs.items():
            t = truth[name]
            for key, field in zip('FSJ', ('dF', 'dS', 'J')):
                line = cert['bounds'][key]
                self.assertEqual((line['lb'], line['ub']), (t[field], t[field]))
            self.assertEqual(cert['lo'], t['I'])
            self.assertEqual(cert['hi'], t['I'])
            common = set(t['F']['first']) & set(t['S']['first'])
            self.assertEqual(cert['once'], 'zero' if common else 'positive')
        self.assertEqual(certs['shared_first']['lo'], 1)
        self.assertEqual(certs['shared_first']['once'], 'zero')

    def test_fresh_and_retrospective(self):
        totals = load('summary')
        for name, n, matched in [('fresh', 6144, 108), ('retro', 28, 28)]:
            cohort = load(name)
            self.assertEqual(sum(cohort['flow'].values()), n)
            self.assertEqual(cohort['flow']['matched'], matched)
            rows = load(name + '_bounds')
            self.assertEqual(len(rows), matched)
            self.assertEqual(totals[name], self.json_summary(rows))
            self.assertEqual(len(cohort['cases']), matched)
            for case, row in zip(cohort['cases'], rows):
                self.assertEqual(case['seed'], row['seed'])
                self.assertEqual(case['gap'], row['gap'])
                self.assertEqual(name == 'fresh', 580000 <= row['seed'] < 586144)
                pivot = case['cut'] - row['gap'] - 2
                u, v = case['fast'], case['slow']
                self.assertEqual((len(u), len(v)), (case['cut'], case['cut']))
                self.assertEqual(u[:pivot], v[:pivot])
                self.assertIn(u[pivot:pivot+2], ('01', '10'))
                self.assertEqual(v[pivot:pivot+2], '66')
                self.assertEqual(u[pivot+2:], v[pivot+2:])
                arms = case['arms']
                x, y = [arms[k+'_skip']['reward'] - arms[k+'_keep']['reward']
                        for k in ('active', 'sham')]
                self.assertEqual(row['expert'], 'flip' if x*y < 0 else 'tie')
                out = row['bounds']
                lo, hi = interval(*([out[k][side] for k in 'FSJ'] for side in ('lb', 'ub')))
                self.assertEqual((row['lo'], row['hi']), (lo, hi))
                self.assertEqual(row['tag'], 'positive' if lo else 'zero' if not hi else 'unknown')
                self.assertEqual(sum(out['J']['times']), out['J']['ub'])
                self.assertLessEqual(*out['J']['times'])
                self.assertTrue(row['native_equivalent'])
                if row['tag'] == 'positive' and row['once'] == 'zero':
                    self.assertGreaterEqual(shared(row), 1)

    @staticmethod
    def json_summary(rows):
        import json
        return json.loads(json.dumps(summarize(rows)))

    def test_two_decision_failures(self):
        rows = {r['seed']: r for r in load('fresh_bounds')}
        self.assertEqual(rows[580226]['expert'], 'flip')
        self.assertEqual(rows[580226]['hi'], 0)
        self.assertEqual(rows[581715]['expert'], 'tie')
        self.assertGreaterEqual(shared(rows[581715]), 21)
        self.assertEqual(rows[581715]['lo'], 1)
        self.assertGreaterEqual(shared(rows[581674]), 32)
