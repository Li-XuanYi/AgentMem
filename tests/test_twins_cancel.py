"""Check inferred compensations against independent full-table enumeration."""

from itertools import permutations, product
import json
from pathlib import Path
import unittest

from experiments.twins import arity, cancel, joint, noisy


ROOT = Path(cancel.__file__).parent


def data(name):
    return json.loads((ROOT / (name + ".json")).read_text("utf8"))


class CancellationTests(unittest.TestCase):
    def test_pool_and_exclusion_gap(self):
        for m in (2, 3, 4, 6):
            possible = list(cancel.pool(m))
            self.assertEqual(possible, sorted(set(possible),
                                             key=lambda p: (cancel.uniform_order(p[0]), p)))
            for f in permutations(range(m)):
                d = cancel.uniform_order(f)
                if d <= 1:
                    continue
                if m <= 4:
                    brute = {g for g in permutations(range(m)) if cancel.after(f, g) == cancel.after(g, f)}
                    self.assertEqual(set(cancel.commuting(f, d)), brute)
            identity = tuple(range(m))
            pairs = [(identity, identity)]+possible
            if m == 6:
                t = cancel.hidden("permutations", 42)
                arr = [[t.transitions[x][t.decoding.index(y)] for y in range(m)] for x in range(m)]
            else:
                arr = [[(x+y) % m for y in range(m)] for x in range(m)]
            valid = set()
            for f, g in pairs:
                diff = sum(arr[x][y] != arr[f[x]][g[y]] for x, y in product(range(m), repeat=2))
                if not diff:
                    valid.add((f, g))
                else:
                    self.assertGreaterEqual(diff, 2*m)
            self.assertEqual(len(valid), m)
            self.assertEqual(len(list(cancel.materialize(m, valid))), m if m != 6 else 1)

    def test_larger_noncommuting(self):
        saved = data("eight")
        for kind in ("dihedral", "quaternion"):
            row = cancel.run(kind, 29900)
            self.assertEqual(json.loads(json.dumps(row)),
                             next(x for x in saved if x["name"] == kind))
            self.assertEqual(len(row["audit"]["origins"]), 2)
            self.assertEqual(max(row["trials"]), 3)
            self.assertTrue(row["correct"])

    def test_noisy_anchor(self):
        p = .02
        seen = []
        class Recorder(noisy.Judge):
            def decide(self, observe, low, high, error):
                seen.append((low, high))
        for m in (2, 3, 4):
            groups = [(i,) for i in range(m)]
            world = arity.World(tuple(tuple((i+j) % m for j in range(m)) for i in range(m)),
                                tuple((int(i == 0),) for i in range(m)), 0, tuple(range(m)))
            for z in range(m):
                plan = arity.identity(m, z)
                Recorder(None, p).anchor(groups, plan, .001)
                law = arity.law(world, groups, plan)
                probability = sum(float(mass)*(1-p)**sum(row)*p**(len(row)-sum(row))
                                  for row, mass in law.items())
                self.assertAlmostEqual(probability, seen[-1][int(z == 0)])

    def test_reproduction(self):
        self.assertEqual(data("cancel"), json.loads(json.dumps(cancel.study())))
        self.assertEqual(data("noisy"), json.loads(json.dumps(noisy.study())))

    def test_old_bit_must_participate(self):
        r = joint.run(29900)
        self.assertEqual(json.loads(json.dumps(r)), data("joint")[0])
        self.assertEqual(r["joint"], 16)
        self.assertEqual(r["fiber_sizes"], [2]*8)
        self.assertEqual(len(r["failed"]), 4)
        witness = r["example"]
        self.assertTrue(witness["continuation"])
        def end(env, w):
            state = 0
            for i in w:
                state = env.transitions[state][i]
            return state
        old, new = cancel.eight(29900, False), cancel.eight(29900, True)
        u, v = witness["first"], witness["second"]
        self.assertEqual(end(old, u), end(old, v))
        path, q = witness["continuation"], witness["query"]
        self.assertNotEqual(new.answers[end(new, u+path)][q], new.answers[end(new, v+path)][q])
