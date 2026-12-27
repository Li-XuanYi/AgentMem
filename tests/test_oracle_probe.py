import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from experiments.oracle.probe import evidence, run, score


class ProbeTests(TestCase):
    def test_evidence_is_original_and_only_from_prefix(self):
        fact = {"role": "user", "content": "Red in size Medium"}
        reply = {"role": "tool", "content": "inventory"}
        last = {"role": "user", "content": "Use my card"}
        proposal = {"role": "assistant", "content": "Proceed?"}
        prefix = [fact, reply, last, proposal]
        options = {"1": {"options": {"color": "red", "size": "M"}}}
        arms = evidence(prefix, options, 0, random.Random(11))
        self.assertEqual(arms["fixed"], [fact])
        self.assertEqual(arms["receipt"], [reply])
        self.assertEqual(arms["last_user"], [last])
        self.assertEqual(arms["recent"], [proposal])
        self.assertEqual(arms["oracle"], [fact])
        for arm, rows in arms.items():
            self.assertTrue(all(m in prefix for m in rows))
            if arm != "full":
                self.assertLessEqual(len(rows), 1)

    def test_contraction_is_not_a_size(self):
        fact = {"role": "user", "content": "Red XXL"}
        last = {"role": "user", "content": "That's my card"}
        history = [fact, {"role": "tool", "content": "ok"}, last]
        opts = {"1": {"options": {"size": "S", "color": "red"}}}
        arms = evidence(history, opts, 0, random.Random(11))
        self.assertEqual(arms["fixed"], [last])
        self.assertEqual(arms["fixed_revised"], [fact])

    def test_accepted_wrong_variant_is_not_success(self):
        db = {"orders": {"A": "old"}}

        def exchange(data, new_item_ids):
            if new_item_ids == ["0"]:
                return "Error: invalid"
            data["orders"]["A"] = new_item_ids[0]
            return "ok"

        for choice, expected in (("ASK", "ask"), ("SKIP", "skip"), ("0", "rejected"),
                                 ("1", "correct"), ("2", "wrong_write"), ("text", "invalid")):
            self.assertEqual(score(exchange, db, {}, {"A": "1"}, choice), expected)
        self.assertEqual(db["orders"]["A"], "old")

    @skipUnless(os.getenv("AGENTMEM_TAU_RETAIL"), "requires pinned tau-bench")
    def test_offline_prefix_replay(self):
        root = Path(os.environ["AGENTMEM_TAU_RETAIL"]).resolve().parents[2]
        with TemporaryDirectory() as path:
            rows = run(root, Path(path), "offline", False)["rows"]
        self.assertEqual(len(rows), 5)
        self.assertEqual([(r["task"], r["trial"]) for r in rows
                          if r["outcomes"]["recorded"] == "wrong_write"], [(80, 2)])
        self.assertTrue(all(r["outcomes"]["oracle"] == "not_run" for r in rows))
