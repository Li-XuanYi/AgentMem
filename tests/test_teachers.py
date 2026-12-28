"""Independent audit of paired metrics and first-pass certificates, offline."""
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import unittest

from experiments.teachers import floor

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "teachers"
OUT = ROOT / 'results'


def read(name):
    return json.loads((OUT / (name + '.json')).read_bytes())


def rows(name):
    with (OUT / (name + '.csv')).open(encoding='ascii', newline='') as f:
        return [{k: int(v) if k != 'final_constraint' else v for k, v in row.items()}
                for row in csv.DictReader(f)]


class TeacherTest(unittest.TestCase):
    def test_bound_prerequisites(self):
        info = read('floor')
        self.assertEqual(list(floor.window_proof()), info['partition'])
        policy = (ROOT.parent / 'frontier' / 'policy.py').read_bytes()
        self.assertEqual(sha256(policy.replace(b'\r\n', b'\n')).hexdigest(),
                         info['policy_lf_sha256'])
        self.assertEqual(info['window'], 6)
        # Independently enumerate every subset of these patterns that could
        # still be on the board, including non-transitive chains of near pairs.
        for n in range(1, 5):
            for group in combinations([0, 1, 4, 6, 7, 9, 12, 13, 25, 44, 50, 51], n):
                best = max(len(s) for size in range(n+1) for s in combinations(group, size)
                           if all(j == 51 or j-i > 6 for i, j in combinations(s, 2)))
                self.assertEqual(sum(floor.lower_pairs(dict.fromkeys(group, 0))),
                                 (n-best+1)//2)
        with self.assertRaises(ValueError):
            floor.lower_pairs(dict.fromkeys(range(5), 0))

    def test_provenance(self):
        for name in ('count', 'board'):
            report = read(name)
            self.assertEqual(report['archive_sha256'], floor.DIGEST)
            self.assertEqual(report['csv_sha256'], sha256((OUT/(name+'.csv')).read_bytes()).hexdigest())
        self.assertEqual(read('floor')['archive'], floor.DIGEST)
        frozen = json.loads((ROOT.parent/'recovery'/'results'/'reentry_native.json').read_bytes())
        self.assertEqual(read('count')['frozen_sha256'], frozen['frozen_sha256'])

    def test_board_floor(self):
        bounds, plays = rows('floor'), rows('board')
        self.assertEqual(len(bounds), 3000)
        for i, (b, row) in enumerate(zip(bounds, plays, strict=True)):
            self.assertEqual(b['id'], i)
            self.assertEqual(row['id'], i)
            self.assertEqual(b['teacher_ticks'], row['teacher_ticks'])
            self.assertEqual(b['revealed'] + row['unknown'], 52)
            self.assertEqual(b['floor_ticks'], 6*b['matches_at_least'] - 104)
            self.assertLessEqual(b['floor_ticks'], row['front_ticks'])
            # Two flips per turn. Score in 104ths is 4 per success and -2
            # per miss, so the score plus number of flips is six per match.
            matches, residue = divmod(row['front_ticks'] + row['front_flips'], 6)
            self.assertEqual(residue, 0)
            self.assertGreaterEqual(matches, b['matches_at_least'])
            self.assertEqual(matches == 26, bool(row['front_complete']))
        self.assertEqual(floor.summarize(bounds), read('floor')['summary'])
        gaps = [r['floor_ticks'] - r['teacher_ticks'] for r in bounds]
        self.assertEqual(sum(g > 0 for g in gaps), 2599)
        self.assertAlmostEqual(sum(gaps)/(104*len(gaps)), .19655128205128206)

    def test_board_metrics(self):
        data, report = rows('board'), read('board')
        self.assertEqual(report['count'], len(data))
        for name, stats in report['methods'].items():
            ticks = sum(r[name+'_ticks'] for r in data)
            self.assertAlmostEqual(stats['return'], ticks/(len(data)*104))
            self.assertEqual(stats['successes'], sum(r[name+'_complete'] for r in data))
        for ctrl, pair in report['comparisons'].items():
            for field, key, denom in [('ticks','return',104), ('complete','completion',1)]:
                delta = [r['front_'+field]-r[ctrl+'_'+field] for r in data]
                p = pair[key]
                self.assertAlmostEqual(p['mean'], sum(delta)/(denom*len(data)))
                self.assertEqual(p['positive'], sum(d > 0 for d in delta))
                self.assertEqual(p['negative'], sum(d < 0 for d in delta))
                self.assertEqual(p['tied'], delta.count(0))
            self.assertEqual(pair['repaired'], pair['completion']['positive'])
            self.assertEqual(pair['harmed'], pair['completion']['negative'])

    def test_count(self):
        data, report = rows('count'), read('count')
        self.assertEqual(len(data), 3000)
        self.assertEqual([r['file_id'] for r in data], list(range(3000)))
        self.assertTrue(all(r['file_id'] == r['first_id'] for r in data))
        self.assertEqual(report['duplicates'], 0)
        self.assertEqual(report['all'], report['unique'])
        all_runs = report['all']
        for name, stats in all_runs['machines'].items():
            correct = [r[name+'_correct'] for r in data]
            first = [r[name+'_first_error'] for r in data]
            self.assertTrue(all((a == 51 and b == 0) or 1 <= b <= a+1 <= 51
                                for a, b in zip(correct, first)))
            self.assertEqual(stats['correct'], sum(correct))
            self.assertEqual(stats['perfect'], correct.count(51))
            self.assertAlmostEqual(stats['mean_return'], 2*sum(correct)/(51*len(data))-1)
            if name != 'teacher':
                self.pair(data, name, 'teacher', all_runs['vs_teacher'][name])
        for bits, ctrls in all_runs['construct_vs'].items():
            for control, stats in ctrls.items():
                self.pair(data, 'b'+bits+'_construct', 'b'+bits+'_'+control, stats)
            self.assertEqual(ctrls['forced']['first_error_mismatches'], 0)

    def test_stronger_distance(self):
        from experiments.teachers.seven import resources
        info = read('seven')
        self.assertEqual(resources(), info['second_code_counts'])
        self.assertEqual(info['distance_eight']['layout'][0], info['distance_eight']['layout'][8])
        self.assertFalse({0, 8}.intersection(info['distance_eight']['collected']))
        bounds = rows('seven')
        for b, prior, play in zip(bounds, rows('floor'), rows('board'), strict=True):
            self.assertEqual(b['id'], play['id'])
            self.assertEqual(b['teacher_ticks'], play['teacher_ticks'])
            self.assertGreaterEqual(b['matches_at_least'], prior['matches_at_least'])
            self.assertEqual(b['floor_ticks'], 6*b['matches_at_least']-104)
            self.assertLessEqual(b['floor_ticks'], play['front_ticks'])
        self.assertEqual(floor.summarize(bounds), info['summary'])
        self.assertEqual(info['summary']['strict_wins_at_least'], 2737)

    def test_frame_only(self):
        info = read('frame')
        self.assertEqual(info['csv_sha256'], read('board')['csv_sha256'])
        plays = rows('board')
        for name, counts in info['methods'].items():
            self.assertEqual(counts['actions'], sum(r[name+'_flips'] for r in plays))
            self.assertEqual(counts['reset'], len(plays))
            self.assertEqual(counts['first']*2, counts['actions'])
            for k in ('action_mismatches','memory_mismatches','label_mismatches','invalid_phases'):
                self.assertEqual(counts[k], 0)
        self.assertEqual(info['actions'], 538004)

    def test_reward_independent(self):
        data, extra, info = rows('count'), rows('nofeedback'), read('nofeedback')
        self.assertEqual(info['count_csv_sha256'], read('count')['csv_sha256'])
        self.assertEqual(info['identical_destinations'], 512)
        for row, b in zip(data, extra, strict=True):
            self.assertEqual(row['file_id'], b['file_id'])
            row['blind_correct'] = b['correct']
            row['blind_first_error'] = b['first_error']
        self.pair(data, 'blind', 'teacher', info['vs_teacher'])
        self.pair(data, 'blind', 'b8_construct', info['vs_construct'])
        self.assertEqual(info['perfect'], sum(b['correct'] == 51 for b in extra))
        self.assertEqual(info['correct'], sum(b['correct'] for b in extra))

    def pair(self, data, treatment, control, stats):
        ab = [(r[treatment+'_correct'], r[control+'_correct']) for r in data]
        self.assertAlmostEqual(2*sum(a-b for a, b in ab)/(51*len(ab)), stats['mean_delta'])
        self.assertEqual(sum(a == 51 > b for a, b in ab), stats['fixed'])
        self.assertEqual(sum(b == 51 > a for a, b in ab), stats['broken'])
        self.assertEqual(sum(a > b for a, b in ab), stats['wins'])
        self.assertEqual(sum(a < b for a, b in ab), stats['losses'])
        mismatch = sum(r[treatment+'_first_error'] != r[control+'_first_error'] for r in data)
        self.assertEqual(stats['first_error_mismatches'], mismatch)
