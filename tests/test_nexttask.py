from itertools import product
import json
import os
from pathlib import Path
import random
import unittest

from experiments.nexttask import collision, learn, links, merit, tau


ROOT = Path(__file__).parents[1]/"experiments"/"nexttask"


def result(name):
    return json.loads((ROOT/(name+".json")).read_text("utf8"))


class NextTaskTests(unittest.TestCase):
    def test_margins(self):
        for n in range(7):
            for x, y in product(range(n+1), repeat=2):
                lo, hi = learn.frechet(n, x, y)
                actual = {sum(a[:x]) for a in product((0, 1), repeat=n) if sum(a) == y}
                self.assertEqual(actual, set(range(lo, hi+1)))
        self.assertEqual(learn.interval((5, 4), (4, 2), (4, 2)), (1, 4))
        for a, b in product((0, 1), repeat=2):
            self.assertEqual(learn.contrast(0, a)+learn.contrast(1, b), 2*(b-a))

    def test_stream(self):
        patterns = {"a": (("a", "b", "a"), True), "b": (("b", "a"), False)}
        m = learn.Machine.restore(learn.Machine(["a"], patterns).packet())
        for n in range(1, 9):
            for events in product("abc", repeat=n):
                target = events[-1]
                expected = target == "a"
                if target in patterns:
                    word, hit = patterns[target]
                    if (word in learn.motifs(events)) == hit:
                        expected = not expected
                packet = (0, 0, None)
                for x in events:
                    packet = json.loads(json.dumps(m.advance(packet, x)))
                self.assertEqual(m.finish(packet), expected)
                self.assertEqual(m.run(events), expected)

    def test_ambiguity_and_feedback(self):
        # Same early and late margins, opposite joint credits at (a,x).
        a, b = learn.Margins(), learn.Margins()
        for events, r in [(("a", "x"), 1), (("b", "y"), 1),
                          (("a", "y"), 0), (("b", "x"), 0)]:
            for _ in range(4):
                a.observe(events, 1, r)
                b.observe(events, 1, 1-r)
        self.assertEqual(a.packet(), b.packet())
        self.assertEqual(learn.propose(a), learn.propose(b))
        self.assertEqual(learn.interval(a.total, a.history[("a",)], a.last["x"]), (-4, 4))
        self.assertEqual(learn.Margins.restore(a.packet()), a)

    def test_disjoint_and_hidden(self):
        data = [tau.Pair(i, ("a", "b"), (), (1, 0), (1, 1)) for i in range(10)]
        for fold in range(5):
            a, b, test = tau.split(data, fold, random.Random(17))
            self.assertEqual(len(a)+len(b), 8)
            self.assertEqual({x.task for x in test}, {fold, fold+5})
            for x, arm, label in a+b:
                self.assertEqual(len(x), 2)
                self.assertEqual(arm, 1-label)
        visible = tau.visible([dict(role="system", content="label"),
                               dict(role="tool", name="call", content="Error: unavailable")])
        self.assertEqual(visible, (("-call",), ("-call",)))

    def test_assignment(self):
        for m in (2, 4, 6):
            for mode in ("original", "aligned", "spread", "apart"):
                p = links.meter(m, mode)
                self.assertEqual(p[0][0], dict(original=0, aligned=.5, spread=.25, apart=0)[mode])
                self.assertLessEqual(sum(p[0]), m/4 + 1e-9)
                if mode != "original":
                    self.assertAlmostEqual(sum(p[0]), m/4)
                for seed in range(12):
                    batches = links.schedule(m, mode, random.Random(seed))
                    self.assertEqual(sorted(i for i, _, _ in batches), list(range(m)))
                    self.assertEqual(sorted(j for _, j, _ in batches), list(range(m)))
                    dummy = [tau.Pair(i, ("t",), (), (0, 1), (1, 1)) for i in range(m)]
                    labels = links.reveal(dummy, batches)
                    self.assertEqual(len(labels), m)
                    joined = links.join([x.events for x in dummy], labels)
                    self.assertEqual(links.all_links(joined, lambda _: True), (len(joined), 0))
                    if mode != "spread":
                        self.assertEqual(len(joined), m//2 if mode == "aligned" else 0)

    def test_collisions(self):
        def trace(s):
            return [dict(role="assistant", tool_calls=[dict(function=dict(
                name="do", arguments={"target": s}))]),
                dict(role="tool", name="do", content="ok")]
        records = {(0, i): dict(traj=trace("left" if i < 2 else "right"),
                                reward=int(i in (0, 3))) for i in range(4)}
        result_a = collision.audit(records)["counts"]
        self.assertEqual((result_a["opposite"], result_a["different_args"],
                          result_a["different_links"]), (1, 1, 0))
        data = result("collision")
        sums = [sum(x["counts"].get(k, 0) for x in data.values())
                for k in ("groups", "contrasts", "different_args", "different_links")]
        self.assertEqual(sums, [15, 24, 21, 4])

    @unittest.skipUnless(os.environ.get("AGENTMEM_TAU_LOGS"), "optional tau traces absent")
    def test_collision_data(self):
        root = Path(os.environ["AGENTMEM_TAU_LOGS"])
        self.assertEqual(json.loads(json.dumps(collision.run(root))), result("collision"))

    def test_frozen_counts(self):
        v = result("tau")
        items = [x for x in v.values() if isinstance(x, dict) and "pairs" in x]
        self.assertEqual(sum(x["pairs"] for x in items), 990)
        self.assertEqual(sum(x["discordant"] for x in items), 241)
        self.assertEqual(round(sum(x["average"]["paired_changes"]*80 for x in items)), 34)
        for name, record in result("links").items():
            if "check" in record:
                check = record["check"]
                self.assertIsNone(check["expected"]["original"])
                self.assertEqual(check["expected"]["spread"], check["truth"])
        for data in result("preflight").values():
            self.assertEqual(data["none"]["earned"], 0)
            self.assertEqual(data["latest"]["complete"], 100)
            self.assertEqual(data["full"]["earned"], 200)

    @unittest.skipUnless(os.environ.get("AGENTMEM_MERIT"), "optional MERIT source absent")
    def test_merit(self):
        real = merit.run(Path(os.environ["AGENTMEM_MERIT"]))
        self.assertEqual(json.loads(json.dumps(real)), result("preflight"))

    @unittest.skipUnless(os.environ.get("AGENTMEM_TAU_LOGS"), "optional tau traces absent")
    def test_tau(self):
        root = Path(os.environ["AGENTMEM_TAU_LOGS"])
        for module in (links, tau):
            name = module.__name__.split(".")[-1]
            self.assertEqual(json.loads(json.dumps(module.run(root))), result(name))
