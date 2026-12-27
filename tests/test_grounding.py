import itertools
import json
import os
from pathlib import Path
import unittest

from experiments.grounding.basis import Event, bound, compact, read, saturate
from experiments.grounding.learn import Probe, fit
from experiments.grounding.sandbox import MODELS, Sandbox, Score, read as traces
from experiments.grounding.stream import facts, scan
from experiments.grounding.stress import subsets


DIR = Path(__file__).resolve().parents[1] / "experiments" / "grounding"


class TestBasis(unittest.TestCase):
    def test_exact_merge_minimal(self):
        choices = [("u", 1, (1, 2)), ("u", 6, (1,)), ("u", 4, (2, 3)),
                   ("a", 3, ()), ("a", 7, (0,))]
        for hist in itertools.product(choices, repeat=4):
            seq = [Event(i, *x) for i, x in enumerate(hist)]
            b = 1
            keep = compact(seq, 3, b)
            self.assertEqual(keep, compact(compact(seq[:2], 3, b) + compact(seq[2:], 3, b), 3, b))
            seen = set()
            for channels in ("a", "u", "au"):
                for i, j in itertools.combinations(range(3), 2):
                    for bad in subsets(range(4), b):
                        expect = read(seq, channels, i, j, bad)
                        self.assertEqual(expect, read(keep, channels, i, j, bad))
                        if expect:
                            seen.add(expect)
            self.assertEqual(set(keep), seen)

    def test_tight(self):
        for r, b in itertools.product(range(4), repeat=2):
            seq = saturate(5, r, b)
            self.assertEqual(len(seq), bound(5, r, b))
            self.assertEqual(compact(seq, 5, b), seq)
        with self.assertRaises(ValueError):
            compact(seq[::-1], 5, 1)

    def test_conditional_recovery(self):
        seq = [Event(0, "u/s/x", 2, (0, 1)), Event(1, "u/s/x", 1, (0, 2)),
               Event(2, "u/n/y", 1, (0, 2))]
        self.assertIn("recover(u/s/x|u/n/y)", facts(seq, 0, 1))
        self.assertNotIn("recover(u/s/x|u/n/y)", facts(compact(seq, 2, 0), 0, 1))
        self.assertIsNone(read(seq, {"u/s/x"}, 0, 1, [0]))

    def test_new_test_depends_on_shared_evidence(self):
        from experiments.grounding.invent import discover, evaluate_depth, run, update
        import random
        def case(s):
            return ([Event(0, "x", 1, (4,)), Event(1, "x", 2, (7,)),
                     Event(2, "z", 2, (s,))], (0, 1))
        left, right = case(7), case(9)
        renamed = ([e._replace(sources=tuple(s + 23 for s in e.sources))
                    for e in left[0]], left[1])
        self.assertIsNone(discover(left, renamed, 3))
        self.assertIsNone(discover(left, right, 0))
        word = discover(left, right, 1)
        self.assertEqual(len(word.script), 1)
        self.assertNotEqual(run(word, *left), run(word, *right))
        rng = random.Random(313)
        for _ in range(50):
            def draw():
                return ([Event(i, rng.choice("xz"), rng.choice((1, 2)),
                               (rng.randrange(5), rng.randrange(5))) for i in range(7)], (0, 1))
            x, y = draw(), draw()
            test = discover(x, y, 2)
            self.assertEqual(len(test.script) if test else None, evaluate_depth(x, y, 2))
            if test:
                for seq, pair in (x, y):
                    mem = []
                    for event in seq:
                        mem = update(mem, [event], test, 2)
                    self.assertEqual(run(test, mem, pair), run(test, seq, pair))

    def test_contrasts(self):
        c = json.loads((DIR / "contrasts.json").read_bytes())
        self.assertEqual(len(c["pairs"]), 24)
        self.assertEqual(c["counts"]["output_diff_before"], 0)
        self.assertEqual(c["counts"]["no_longer_opposite"], 1)

    def test_compile(self):
        a, b = "a", "recover(u/s/x|u/n/y)"
        pos = frozenset([a, b])
        train = [Probe(t, "p", pos, frozenset([x]), 0, 1, 0, 0)
                 for t, x in enumerate((a, b))]
        self.assertEqual(fit(train, "strict"), {"p": [(a, b)]})
        self.assertFalse(fit(train, "ordinary"))
        self.assertFalse(fit(train, "legacy"))
        self.assertFalse(fit(train[:1] * 5, "strict"))

    def test_unknown_fields_and_causality(self):
        trace = [{"role": "tool", "name": "foo",
                  "content": '{"z":{"aa":{"x":"LEFT"},"bb":{"x":"right"}}}'},
                 {"role": "user", "content": "choose right"},
                 {"role": "assistant", "content": "left", "tool_calls": [
                     {"function": {"name": "bar", "arguments": '{"k":["aa"]}'}}]}]
        x = scan(trace)[0]
        self.assertEqual(x, scan(trace + [{"role": "user", "content": "choose left"}])[0])
        self.assertEqual(len(x), 1)
        self.assertEqual(x[0].role, "foo/z:k.[]")
        self.assertEqual(x[0].evidence[0].mask, 2)
        # An explicit limitation. Literal matching discards the negation.
        trace[1]["content"] = "do not choose right"
        self.assertEqual(x[0].evidence, scan(trace)[0][0].evidence)

    def test_skip_control_and_reuse(self):
        from experiments.grounding.null import collisions, key
        def case(s):
            return ((Event(0, "x", 1, (4,)), Event(1, "x", 2, (7,)),
                     Event(2, "z", 2, (s,))), (0, 1))
        left, right = case(7), case(9)
        bucket = ("p", key(*left))
        self.assertEqual(bucket[1], key(*right))
        counts = collisions({bucket: [(0, left), (1, left)]},
                            {bucket: [(5, right), (6, right)]})
        self.assertEqual(counts["same_direction"], 2)
        self.assertEqual(counts["requires_another_channel"], 4)
        report = json.loads((DIR / "null.json").read_bytes())
        self.assertEqual(sum(x["skip_pass"] for x in report["by_role"].values()), 165)
        self.assertEqual(report["trials"], {"skip_fail": 73, "skip_pass": 9})
        d = report["defects"]
        self.assertEqual(d["cross_task_pairs"], d["separated"] + d["unresolved"])
        for control in d["controls"].values():
            self.assertEqual(control["pairs"], control["unavailable"] + control["abstain"] +
                             control["same_direction"] + control["wrong_direction"])
        self.assertEqual(d["with_program"], d["abstain"] + d["same_direction"] + d["wrong_direction"])

    def test_results(self):
        data = json.loads((DIR / "audit.json").read_bytes())
        self.assertEqual(data["counts"]["traces"], 1380)
        self.assertEqual(data["outcomes"]["full"], data["outcomes"]["strict"])
        for row in data["outcomes"].values():
            self.assertEqual(row["success"], data["counts"]["strict"] + row["fixed"] - row["broken"])
        for row in json.loads((DIR / "stress.json").read_bytes()):
            self.assertEqual(row["errors"], 0)
            self.assertLessEqual(row["peak"], row["bound"])


@unittest.skipUnless(os.getenv("AGENTMEM_TAU_LOGS") and os.getenv("AGENTMEM_GROUNDING"),
                     "optional historical traces and pinned tools")
class TestSandbox(unittest.TestCase):
    def test_address_schema_sensitivity(self):
        base = Path(os.environ["AGENTMEM_GROUNDING"])
        world = Sandbox(base / "data", base / "tools")
        row = next(x for m, x in traces(Path(os.environ["AGENTMEM_TAU_LOGS"]))
                   if m == MODELS[1] and x["task_id"] == 111 and x["trial"] == 2)
        action = next(a for a in row["info"]["task"]["actions"] if a["name"] == "modify_user_address")
        profile = world.initial["users"][action["kwargs"]["user_id"]]
        archived = next(json.loads(z["content"])["address"] for z in row["traj"]
                        if z.get("name") == "get_user_details")
        self.assertEqual(Score(world, row).strict, 1)
        self.assertNotIn("province", profile["address"])
        self.assertIn("province", archived)
        profile["address"] = archived
        self.assertEqual(Score(world, row).strict, 0)
