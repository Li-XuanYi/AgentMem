import json
from pathlib import Path
import unittest

from experiments.fourway import study


REPORT = Path(study.__file__).with_name("audit.json")


class FourWayTest(unittest.TestCase):
    def test_fixed_policies(self):
        approved = {k: {"order_id": k} for k in ("A", "B")}
        status = {"A": "return requested", "B": "delivered"}
        memory = json.dumps(dict(policy="ledger-v1", approved=approved, status=status))
        self.assertIsNone(study.decide(memory, "A", self.fail))
        self.assertEqual(study.decide(memory, "B", self.fail), approved["B"])

        # The query policy cannot use either status from the prefix.
        lookup = study.seal(approved, status, None, "A", "lookup-v1")
        self.assertEqual(set(json.loads(lookup)), {"approved", "policy"})
        reads = []

        def read(oid):
            reads.append(oid)
            return json.dumps({"status": status[oid]})

        self.assertEqual(study.decide(lookup, "B", read), approved["B"])
        self.assertIsNone(study.decide(lookup, "A", read))
        self.assertEqual(reads, ["B", "A"])

    def test_checked_in_diagnostic(self):
        report = json.loads(REPORT.read_bytes())
        self.assertFalse(report["strict_prefix_fork"])
        self.assertEqual(report["eligible_pairs"], 1)
        self.assertEqual(report["identical_input_replays"], 2)
        self.assertEqual(report["changed_argument"], "item_ids multiplicity")
        expected = {("accepted", "Q1"): "skip", ("accepted", "Q2"): "submit",
                    ("rejected", "Q1"): "submit", ("rejected", "Q2"): "submit"}
        self.assertCountEqual([(r["first_A"], r["request"]) for r in report["rows"]], expected.keys())
        for row in report["rows"]:
            for policy, reads in (("ledger-v1", 0), ("lookup-v1", 1)):
                result = row[policy]
                self.assertTrue(result["passed"])
                self.assertEqual(result["action"], expected[row["first_A"], row["request"]])
                self.assertEqual(result["reads"], reads)
                self.assertGreater(result["memory_bytes"], 0)

    @unittest.skipUnless(study.RETAIL.is_dir() and study.LOOKUP.is_file(),
                         "local retail checkout and lookup tool required")
    def test_pinned_tools_reproduce_table(self):
        self.assertEqual(study.run(), json.loads(REPORT.read_bytes()))


if __name__ == "__main__":
    unittest.main()
