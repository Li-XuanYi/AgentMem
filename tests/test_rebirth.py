"""Exact laws, script isolation and fold execution for the late-program study."""

from fractions import Fraction
from importlib.util import find_spec
import json
import os
from pathlib import Path
from random import Random
import unittest

from experiments.rebirth.bank import Bank, Law, split
from experiments.rebirth.bench import Visible, partition
from experiments.rebirth.exact import check
from experiments.rebirth.tape import Tape, tail
from experiments.rebirth import capacity


DIR = Path(__file__).resolve().parents[1] / "experiments" / "rebirth"


class Record:
    def start(self):
        return ()

    def step(self, state, row, reset):
        return (() if reset else state) + (row,)


def nominate(i, x):
    return x % 2 == 0


class TestRebirth(unittest.TestCase):
    def test_exact(self):
        # Sum over all menus and all upper budgets at each of three clock rates.
        count = 3 * sum((t + 2) * 2**(t-1) for t in range(1, 6))
        self.assertEqual(check(5), {"laws": count, "max_t": 5, "mismatches": 0})

    def test_allocation(self):
        self.assertEqual(capacity.verify(), {"bounds": 672, "independent_splits": 336})

    def test_boundaries(self):
        self.assertEqual(tail(16, 0, 0), 1)
        self.assertEqual(tail(16, 1, 1), 1)
        self.assertEqual(tail(16, 2, 2), Fraction(255, 256))
        with self.assertRaises(ValueError):
            split(Law(6, 3, 2, 1), 3, 2, Random(1))
        with self.assertRaises(ValueError):
            Tape(1, 1, Random(3))

    def test_rare_erasure_and_one_use(self):
        rng = Random(67)
        t = Tape(8, 1, rng)
        t.write(0)
        execute = t.seal(nominate, rng)
        self.assertEqual(execute(Record()), (0,))
        self.assertEqual(execute(Record(), 1), ())
        with self.assertRaises(ValueError):
            t.seal(nominate, rng)
        r = Tape.from_reserve(2, 2, [1, 2, 3, 4], 4, 4)
        execute = r.seal(nominate, rng)
        self.assertNotIn(4, execute(Record(), 1))
        self.assertNotIn(2, execute(Record(), 2))

    def test_adaptive_two_releases(self):
        # First result affects later data, requested budget and the second test.
        # A new clock at the final step should remain fair in both strata.
        rng = Random(301)
        counts = [[0, 0], [0, 0]]
        for _ in range(4000):
            bank = Bank(6, 2, 2, 3, rng)
            for i in range(5):
                bank.write(i)
            a, b, _ = bank.evaluate(1, nominate, Record(), lambda s: 1)
            self.assertNotIn(4, b)
            short = int(len(a) == 1)
            bank.write(5 + short)
            x, _, _ = bank.evaluate(2 * short, nominate, Record(), lambda s: short)
            counts[short][0] += 1
            counts[short][1] += int(len(x) == 1)
            self.assertEqual(x[-1], 5 + short)
        for n, m in counts:
            self.assertGreater(n, 1700)
            self.assertLess(abs(m/n - 0.5), 0.05)
        with self.assertRaises(ValueError):
            bank.evaluate(0, nominate, Record(), lambda s: 0)
        with self.assertRaises(ValueError):
            bank.write(7)

    def test_folds_transitive(self):
        pairs = [dict(task_id=k, task=s) for k, s in [(1, "x"), (2, "y"), (3, "z"), (1, "y")]]
        f, n = partition(pairs)
        self.assertEqual(n, 2)
        self.assertEqual(f["id", 2], f["text", "x"])

    def test_distinguish_one_sided_support(self):
        from experiments.rebirth.cuts import at_cut
        arms = (("early", "end"), ("other", "end"))
        rows = {"1": ("task", arms, ("a", "b")),
                "2": ("task", (arms[0], ("third", "end")), ("b", "c"))}
        result = at_cut(rows, 1)
        self.assertEqual((result["a"], result["b"], result["matched"]), (2, 0, 0))
        rows["3"] = ("task", arms, ("b", "c"))
        self.assertEqual(at_cut(rows, 1)["matched"], 2)
        self.assertEqual(at_cut(rows, 2)["eligible"], 0)

    def test_cuts_summary(self):
        report = json.loads((DIR/"cuts.json").read_bytes())
        overall = report["summary_pair_cuts"]
        for field in overall:
            self.assertEqual(overall[field], sum(x[field] for x in report["by_cut"].values()))
        self.assertEqual((overall["eligible"], overall["b"]), (10169, 0))

    def test_ledger(self):
        report = json.loads((DIR/"dc.json").read_bytes())
        self.assertEqual(len(report["files"]), 16)
        self.assertEqual(report["total"]["blind"]["pairs"], 0)
        self.assertEqual(sum(row["groups"] for row in report["by_domain"].values()), 363)
        for mode, totals in report["total"].items():
            for field, value in totals.items():
                self.assertEqual(value, sum(row["metrics"][mode][field]
                                            for row in report["by_domain"].values()))
            self.assertEqual(totals["arms"], report["total"]["blind"]["arms"]
                             + totals["fixed"] - totals["broken"])

    @unittest.skipUnless(find_spec("numpy"), "optional studies extra")
    def test_invent_unseen_fields(self):
        from experiments.rebirth.learn import fit
        a, b = [Visible(("east", "west"), "move", "here", ((k, "lamp"),))
                for k in ("foo", "bar")]
        m = fit([((a, (1, 0)), (b, (0, 1)))])
        self.assertEqual(len(m.rules), 1)
        history = a.history + b.history * 64
        self.assertEqual(m.stream(history)[1][0][0], m.stream(b.history)[1][0][0])
        self.assertNotEqual(m.stream(a.history)[1][0][0], m.stream(b.history)[1][0][0])

    @unittest.skipUnless(os.getenv("AGENTMEM_DC") and find_spec("numpy"), "optional DC-Bench")
    def test_public_replay(self):
        from experiments.rebirth.study import domain_study
        report = json.loads((DIR/"dc.json").read_bytes())
        got = domain_study(Path(os.environ["AGENTMEM_DC"]), "retaildesk", 106)
        self.assertEqual(report["by_domain"]["retaildesk"]["metrics"], got["metrics"])
