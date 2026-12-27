import json
import os
from pathlib import Path
import unittest

from experiments.versions import calendar, probe, refund_pair, spectrum, study


def saved():
    return json.loads(Path(study.__file__).with_name("results.json").read_text("utf8"))


class VersionChecks(unittest.TestCase):
    def test_interpolation_and_tail(self):
        for n in range(1, 10):
            rows = probe.design(n)
            self.assertAlmostEqual(sum(t.mass for t in rows), 1)
            self.assertAlmostEqual(probe.moments(rows, 1)[1], 2*(2*n-1)**2)
            for j in range(1, 100):
                error = abs(probe.moments(rows, j)[0] - int(j == 1))
                self.assertLessEqual(error, 1e-10 + (j > n)*probe.tail(rows))
        for bad in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                probe.design(bad)

    def test_delayed_coordinate(self):
        for n in range(1, 7):
            rows = spectrum.compile_grid(n)
            for j, row in enumerate(rows, 1):
                self.assertEqual([r.mass for r in row], [r.mass for r in rows[0]])
                best = spectrum.compile_grid(n, known=j)[j-1]
                self.assertGreaterEqual(probe.moments(row, 1)[1]+1e-7,
                                        probe.moments(best, 1)[1]*(1-1e-12))
                for d in range(1, n+1):
                    self.assertAlmostEqual(probe.moments(row, d)[0], float(d == j), places=6)
            one = spectrum.compile_grid(n, known=1)[0]
            for a, b in zip(one, reversed(probe.design(n))):
                self.assertAlmostEqual(a.mass, b.mass)
                self.assertAlmostEqual(a.weight, b.weight)

    def test_settlement(self):
        # Independent arms see the same marginal credits in two populations,
        # but agreement on the union distinguishes them.
        def estimate(old, new, y):
            out = [0.]*4
            for i, hit in enumerate([old, new, old and new]):
                for node in probe.design(3):
                    for j, z in enumerate(probe.settle(i, node, y)):
                        out[j] += z*node.mass*node.p**(1 if hit else 2)/3
            return tuple(round(v, 8) for v in out)

        self.assertEqual(estimate(0, 1, 1), (1, 0, 0, 0))
        self.assertEqual(estimate(1, 0, 1), (0, 1, 0, 0))
        self.assertEqual(estimate(0, 1, 0), (0, 0, 1, 0))
        self.assertEqual(estimate(1, 0, 0), (0, 0, 0, 1))
        self.assertEqual(estimate(1, 1, 0), (0,)*4)
        self.assertEqual(probe.settle(0, probe.design(1)[0], None), (0,)*4)

    def test_long_stream(self):
        gate = probe.Gate(lambda value: value != "withdrawn")
        for i in range(8192):
            gate.write("a", "withdrawn" if i == 3 else "x")
            gate.write("b", "y")
            self.assertEqual(gate.checkpoint(), 13)
        self.assertFalse(gate.allow("a", "x"))
        self.assertTrue(gate.allow("b", "x"))
        self.assertFalse(gate.allow("b", "withdrawn"))

    def test_frozen_fragments(self):
        msg = ("I just promised J dinner with J at Old Place on Monday.\n"
               "Heads up — my dinner with J moved: dinner with J at New Spot on Monday.\n"
               "Dinner with K at Another Spot on Monday.")
        shown, choices = calendar.menu(msg, "Old Place", "J")
        self.assertEqual(shown, ["Old Place", "New Spot"])
        self.assertEqual(calendar.exclude_original(msg, "J", "Old Place", choices), "New Spot")
        self.assertEqual(calendar.cue(msg, "K", "Other"), "Other")

    def test_same_unordered_different_live(self):
        text = "CUST-123 ORD-456 40 cents NOT process 40 cents"
        old, new = refund_pair.rewrite(text, 40), refund_pair.rewrite(text, 90)
        a, b = refund_pair.freeze([old, new]), refund_pair.freeze([new, old])
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[-1], b[-1])
        self.assertIsNone(refund_pair.choose(a[2], a[3], {"status": "delivered"},
                                             "keep it on hold", "ledger"))
        with self.assertRaises(ValueError):
            refund_pair.rewrite("missing agreement", 45)

    @unittest.skipUnless(os.getenv("AGENTMEM_MERIT"), "optional MERIT tools absent")
    def test_refunds(self):
        result = refund_pair.run(Path(os.environ["AGENTMEM_MERIT"]))
        path = Path(refund_pair.__file__).with_suffix(".json")
        self.assertEqual(result, json.loads(path.read_text("utf8")))
        self.assertEqual(result["counts"]["unordered_ceiling"], 180)
        self.assertEqual(result["policies"]["ledger"]["correct"], 240)

    def test_report(self):
        report = saved()
        self.assertEqual(json.loads(json.dumps(study.numbers())), report["design"])
        rows = report["traces"]
        self.assertEqual(len(rows["matched"]), 7)
        self.assertEqual(rows["census"]["wrong_with_literal"], 32)
        self.assertTrue(all(x["both"] for x in rows["matched"]))
        baseline = rows["policies"]["trust"]["correct"]
        for policy in rows["policies"].values():
            self.assertEqual(sum(policy[k] for k in ("correct", "wrong", "abstain")), 40)
            self.assertEqual(policy["correct"]-baseline, policy["repaired"]-policy["regressed"])

    @unittest.skipUnless(os.getenv("AGENTMEM_MERIT"), "optional MERIT logs absent")
    def test_reproduce(self):
        report = study.run(Path(os.environ["AGENTMEM_MERIT"]))
        self.assertEqual(json.loads(json.dumps(report)), saved())
