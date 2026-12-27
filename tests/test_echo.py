import itertools
import json
import math
from pathlib import Path
import random
import unittest

from experiments.echo.credit import access, locate, predict
from experiments.echo.learn import learn
from experiments.echo.manual import dictionary, manual
from experiments.echo.routing import (Unsupported, canonical, fit, infer_map,
                                      origin, patterns, transform)
from experiments.echo.runtime import Program
from experiments.echo.study import crossed, replay
from experiments.echo.tools import Tools


class EchoTests(unittest.TestCase):
    def test_column_bound(self):
        # Enumerate all possible constants and single-input relabelings.
        for q in (2, 3, 4):
            for d in (1, 2, 4, 7):
                tests = patterns(d, q)
                columns = list(zip(*tests, strict=True))
                signatures = {(k,)*len(tests) for k in range(q)}
                for j, col in enumerate(columns):
                    for perm in itertools.permutations(range(q)):
                        out = tuple(perm[x] for x in col)
                        self.assertNotIn(out, signatures)
                        signatures.add(out)
                        self.assertEqual(origin(columns, out, q), (j, perm))
                # Any shorter separating design needs more distinct orbits.
                possible = {canonical(w) for w in itertools.product(range(q), repeat=len(tests)-1)
                            if len(set(w)) >= max(2, q-1)}
                self.assertLess(len(possible), d)

    def test_mixed_source(self):
        tags = list(itertools.product(range(2), repeat=2))
        with self.assertRaises(Unsupported):
            infer_map(tags, [(a ^ b,) for a, b in tags], 2)

    def test_extrapolation(self):
        # Train at depths up to 4, then reverse and change both labels.
        rule = fit([[(d-1-j, (1, 0)) for j in range(d)] for d in range(5)])
        row = [1, 0, 0]*300
        self.assertEqual(transform(rule, row, 0), [1-v for v in reversed(row)])

    def test_bisection(self):
        blank = Program(0, [(0, 1), (1, 1), (0, 1)], [None]*3, [], [])
        # A live target 1 needs token 1 as its reset. The first token for
        # target 0 must be an actual constant during access.
        blank.live[0] = (0, 0)
        seq = (2,)*99
        seen = []

        def play(w, a):
            seen.append(len(w))
            return int(w.count(2) % 2 == a)

        self.assertFalse(play(seq, 0))
        witness = locate(blank, [0, 1], seq, play)
        i = witness["cut"]
        self.assertLessEqual(witness["trials"], 1+math.ceil(math.log2(len(seq))))
        self.assertEqual(witness["trials"], len(seen)-1)
        self.assertFalse(play((0,)+seq[i:], 0))
        self.assertTrue(play((0,)+seq[i+1:], 0))

    def test_credit_driven_sqlite_and_queue(self):
        t = Tools(19, mixed=True)
        try:
            rng = random.Random(366)
            episodes = (crossed(t, 32, rng) for _ in range(12))
            p, log = learn(t.play, len(t.events), len(t.targets), jobs=episodes)
            self.assertEqual((log["trials"], log["steps"]), (t.count, t.steps))
            found = {t.events[v["token"]] for v in log["discoveries"]}
            self.assertEqual(found, {("capture", 0), ("capture", 1)})
            self.assertEqual(sorted(len(h[2]) for h in p.probes), [2, 3])
            program = Program.unpack(p.packet())
            forced = [t.key("set", pair) for pair in t.targets]
            for _ in range(8):
                w = crossed(t, 50, rng)
                answer, peak = replay(program, w, "learned", 512)
                self.assertLessEqual(peak, 512)
                self.assertTrue(t.play(w, answer))
                half = predict(program, w[:len(w)//2])
                self.assertEqual(program.restore(program.save(half)), half)
                word = access(program, forced, half)
                self.assertEqual(predict(program, word), half)
                self.assertTrue(t.play(word+tuple(w[len(w)//2:]), answer))
            with self.assertRaises(ValueError):
                program.restore(program.save(half)[:-1])
            self.assertEqual(replay(program, w, "learned", 48)[0], None)
        finally:
            t.close()

    def test_semantic_control_and_late_exception(self):
        t = Tools(19, mixed=True)
        try:
            code = dictionary(t)
            for d in (6, 42):
                w = crossed(t, d, random.Random(21))
                predicted, cap = manual(code, w)
                self.assertLessEqual(cap, 512)
                self.assertTrue(t.play(w, predicted))
            # An otherwise identical tool drops the earliest entry at depth 6.
            class Late:
                def __init__(self, tool):
                    self.tool = tool

                def play(self, w, choice):
                    n = 0
                    changed = []
                    for token in w:
                        changed.append(token)
                        if token == self.tool.key("capture", 1):
                            n += 1
                            if n == 6:
                                changed.append(self.tool.key("accept", 1))
                    return self.tool.play(changed, choice)

            late = Late(t)
            model, _ = learn(late.play, len(t.events), len(t.targets), depth=3)
            word = []
            for i in range(6):
                word.extend([t.key("set", (0, i % 3)), t.key("capture", 1)])
            word.append(t.key("undo", 1))
            a = predict(model, word)[0]
            self.assertTrue(t.play(word, a))
            self.assertFalse(late.play(word, a))
        finally:
            t.close()

    def test_ambiguous_interior(self):
        def rules(d, left, right):
            cut = max(left, d-right)
            targets = list(range(d))
            targets[left:cut] = reversed(targets[left:cut])
            return [(j, (0, 1)) for j in targets]
        for left in range(4):
            rows = [rules(d, left, 3-left) for d in range(9)]
            small = fit(rows[:5])
            deep = fit(rows)
            # Compare source coordinates, independent of a chosen binary row.
            for d in range(1, 28):
                expected = [j for j, _ in rules(d, left, 3-left)]
                for i in range(d):
                    data = [int(k == i) for k in range(d)]
                    self.assertEqual(transform(small, data, 0), data)
                    self.assertEqual(transform(deep, data, 0), [data[j] for j in expected])

    def test_stored_scores(self):
        root = Path(__file__).parents[1]/"experiments"/"echo"
        main = json.loads((root/"results.json").read_text("utf8"))
        active = json.loads((root/"active.json").read_text("utf8"))
        self.assertTrue(main["two_input"]["refused"])
        controls = json.loads((root/"manual.json").read_text("utf8"))
        for item in controls:
            source = main["mixed" if item["mixed"] else "sqlite"][str(item["seed"])]
            steps = sum(v["learned"]["steps"] for v in source["evaluation"].values())
            self.assertEqual(item["main"]["steps"], steps)
            self.assertEqual(item["main"]["success"], item["main"]["jobs"])
        diagnostic = json.loads((root/"depth.json").read_text("utf8"))
        for item in diagnostic:
            self.assertTrue(item["diagnosis"]["hit"])
            r = item["heldout"]
            self.assertEqual(r["new"]-r["old"], r["gains"]-r["losses"])
        for item in active:
            t = item["training"]
            v = item["test"]
            self.assertEqual(v["old"]+v["gains"]-v["losses"], v["new"])
            self.assertEqual(v["old_hit"]+v["repaired"]-v["damaged"], v["new_hit"])
            base = main["mixed" if t["mixed"] else "sqlite"][str(t["seed"])]
            self.assertEqual(sorted(base["training"]["channel_sizes"]), sorted(t["sizes"]))
            for data in base["evaluation"].values():
                self.assertLessEqual(data["learned"]["peak"], 512)
                self.assertLessEqual(data["learned"]["success"], data["learned"]["jobs"])
