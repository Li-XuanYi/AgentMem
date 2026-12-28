"""No optional simulator import in the core suite."""
from collections import Counter
import csv
import itertools
import json
import unittest

from experiments.errands.progress import Program, decode_stages, replay
from experiments.errands.run import LEVELS, OUT
from experiments.errands.score import paired


class ErrandContracts(unittest.TestCase):
    def make(self,widths):
        return Program(decode_stages(widths),(("ball","red"),)*sum(widths))

    def test_state_machine_against_first_hit_semantics(self):
        for widths in ((1,),(2,),(1,1),(1,2),(2,1),(2,2)):
            program = self.make(widths)
            for trace in itertools.product(range(1<<sum(widths)),repeat=3):
                pending = program.start
                for t,hits in enumerate(trace,1):
                    pending = program.advance(pending,hits)
                    self.assertEqual(pending,replay(widths,trace[:t]))

    def test_target_matching_and_order(self):
        p = Program((3,4),(("ball",None),("box","blue"),("door",None)))
        self.assertEqual(p.matches("ball","purple"),1)
        self.assertEqual(p.matches("box","red"),0)
        self.assertEqual(p.advance(7,4),7)
        self.assertEqual(p.advance(7,2),5)
        self.assertEqual(p.advance(5,5),0)
        self.assertEqual(p.advance(7,2,"early"),7)
        self.assertEqual(p.advance(7,2,"serial"),7)
        self.assertEqual(p.advance(7,2,"skip",True),7)
        self.assertEqual(p.advance(7,7,"early"),0)

    def test_temporal_boundary(self):
        p = self.make((1,2))
        self.assertEqual(p.advance(7,5),2)
        self.assertEqual(p.advance(7,5,"boundary"),6)
        self.assertEqual(p.advance(7,5,"late"),6)
        self.assertEqual(p.advance(7,3,"boundary"),4)
        self.assertEqual(p.advance(6,4,"boundary"),2)
        with self.assertRaises(ValueError):
            decode_stages([3])

    def test_single_and_joint_erasure_differ(self):
        p = self.make((2,1))
        for n in range(1,9):
            for subset in itertools.product((False,True),repeat=n):
                state = p.start
                for keep in subset:
                    state = p.advance(state,2,"skip",not keep)
                state = p.advance(state,1)
                self.assertEqual(state,4 if any(subset) else 6)

    def test_public_totals_and_paired_differences(self):
        report = json.loads((OUT/"summary.json").read_bytes())
        tables = {k:{} for k in LEVELS}
        with (OUT/"episodes.csv").open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                arms = tables[r["level"]].setdefault(int(r["seed"]),{"arms":{}})["arms"]
                self.assertNotIn(r["policy"],arms)
                arms[r["policy"]] = {k:float(r[k]) if k=="reward" else int(r[k])
                                     for k in ("reward","success","steps","split")}
        for level,(_,seeds) in LEVELS.items():
            data = tables[level]
            self.assertEqual(sorted(data),list(seeds))
            for name,stats in report[level]["comparison"].items():
                p = paired(list(data.values()),name)
                self.assertEqual(p,{k:stats[k] for k in p})
            self.assertEqual(report[level]["methods"]["ledger"]["successes"],
                             sum(r["arms"]["ledger"]["success"] for r in data.values()))

    def test_credit_tally(self):
        for name,stats in json.loads((OUT/"verification.json").read_bytes()).items():
            self.assertFalse(stats["mismatches"])
            self.assertEqual(stats["counts"]["drop_diff"],0)
            self.assertEqual(stats["counts"]["only_diff"],0)
            rows = stats["episodes"]
            self.assertEqual(sum(r["writes"] for r in rows),stats["counts"]["positions"])
            self.assertEqual(sum(r["saved"] for r in rows if r["writes"]==1),
                             stats["counts"]["drop_saved"])
            self.assertEqual(sum(r["saved"]*r["writes"] for r in rows),
                             stats["counts"]["keep_saved"])

    def test_witness_metadata(self):
        source = json.loads((OUT/"pairs.json").read_bytes())["pairs"]
        controls = json.loads((OUT/"control.json").read_bytes())
        for label,entries in source.items():
            good = [r for r in entries if "certification" in r]
            self.assertEqual(len(good),1)
            for row,conflict in ((good[0],True),(controls[label],False)):
                x,y = row["with_b"],row["without_b"]
                self.assertEqual(len(x),len(y))
                self.assertEqual(sum(a!=b for a,b in zip(x,y)),2)
                self.assertGreaterEqual(row["observations"],16)
                self.assertEqual(x[-row["observations"]:],y[-row["observations"]:])
                self.assertEqual(Counter(x),Counter(y))
                cert = row["certification"]
                for result in (cert["yes"],cert["no"]):
                    length = result["depth"]
                    self.assertEqual(result["visited"][:length],[7**i for i in range(1,length+1)])
                    self.assertEqual({len(s) for s in result["solutions"]},{length})
                    self.assertEqual(set(result["first"]),{s[0] for s in result["solutions"]})
                self.assertEqual(set(cert["yes"]["first"]).isdisjoint(cert["no"]["first"]),
                                 conflict)
                self.assertEqual(cert["without_prior_visit"]["success"],0)
