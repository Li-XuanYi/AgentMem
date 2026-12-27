import json
import os
from pathlib import Path
from unittest import TestCase, skipUnless

from experiments.oracle.skip import alternatives, audit


class SkipTests(TestCase):
    def test_replacement_uses_only_visible_table(self):
        def table(choices):
            return {"name": "get_product_details",
                    "content": json.dumps({"variants": dict.fromkeys(choices)})}

        args = {"item_ids": ["a"], "new_item_ids": ["x"]}
        candidates = list(alternatives([table("ab"), table("ac"), {}, table("ad")], 2, args))
        self.assertEqual(candidates, [(1, "item_ids", {"item_ids": ["c"], "new_item_ids": ["x"]})])
        self.assertEqual(args["item_ids"], ["a"])

    def test_frozen_distinct_controls(self):
        report = json.loads((Path(__file__).resolve().parents[1] / "experiments/oracle/skip.json").read_text())
        for trial, passed in ((0, False), (2, True)):
            row = report.pop(f"gpt-4o/80/{trial}")
            self.assertEqual(row["color_swap"]["passed"], passed)
            self.assertTrue(row["color_swap"]["write"])
            self.assertFalse(any(i["skip"] for i in row["interventions"]))
        self.assertEqual(len(report), 9)
        self.assertEqual(sum(r["reference_errors"] for r in report.values()), 2)
        rows = [i for r in report.values() for i in r["interventions"]]
        self.assertEqual(sum(i["count"] for i in rows), 165)
        for i in rows:
            self.assertTrue(i["skip"] and i["replacement"] and i["replacement_error"])
            self.assertTrue(i["original_write"] and not i["replacement_write"])
            self.assertEqual(i["next_policy"], i["changed_reply"] + 1)

    @skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "needs pinned tau-bench checkout")
    def test_recompute(self):
        folder = Path(os.environ["AGENTMEM_TAU_RETAIL"]).resolve()
        result = audit(folder.parents[2])
        expected = Path(__file__).resolve().parents[1] / "experiments/oracle/skip.json"
        self.assertEqual(result, json.loads(expected.read_text()))
