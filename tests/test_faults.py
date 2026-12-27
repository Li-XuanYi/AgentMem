import json
from fractions import Fraction
from itertools import product
from pathlib import Path
import unittest

from experiments.faults import archive as a, audit, learn, replicas, study, transfer, worlds


def data(name):
    return json.loads(Path(a.__file__).with_name(name+".json").read_text("utf8"))


def clean(obj):
    return json.loads(json.dumps(obj))


def rank(columns):
    pivot = {}
    for column in columns:
        v = list(map(Fraction, column))
        for j in range(len(v)):
            if not v[j]:
                continue
            if j not in pivot:
                pivot[j] = [x/v[j] for x in v]
                break
            v = [x-v[j]*y for x, y in zip(v, pivot[j])]
    return len(pivot)


class AuditCompiler(unittest.TestCase):
    def test_all_symmetric_controllers(self):
        for d in range(1, 4):
            n = 4**d
            trits = [a.trits(i, d) for i in range(n)]
            pool = a.symmetric(d)
            for table, gates in pool:
                self.assertTrue(a.same_fibers(trits, table))
                self.assertEqual(tuple(a.run(gates, a.unpack(i, 2*d)) for i in range(n)), table)
            self.assertEqual(rank([tuple([1]*n)]+[v for v, _ in pool]), 3**d)

    def test_all_partitions_of_four_items(self):
        partitions = set(a.quotient(seq) for seq in product(range(4), repeat=4))
        self.assertEqual(len(partitions), 15)
        for c in partitions:
            m = max(c)+1
            answers = [int(x == y) for x, y in product(c, repeat=2)]
            bank = a.synthesize(2, answers)
            self.assertTrue(a.same_fibers(bank.labels, answers))
            self.assertEqual(rank([(1,)*bank.size, *bank.values]), bank.size)
            if m >= 3:
                self.assertEqual(bank.mode == "tight", m == 4)
            if bank.mode == "two":
                for i, label in enumerate(bank.labels):
                    for j, gates in enumerate(bank.probes):
                        val = any(a.run(g, a.unpack(i, 4)) for g in gates)
                        self.assertEqual(val, j == label)

    def test_linear_kernels(self):
        for mask in range(8):
            keys = [min(x, x ^ mask) for x in range(8)]
            bank = a.synthesize(3, [int(x == y) for x, y in product(keys, repeat=2)])
            self.assertEqual(bank.mode, "tight")
            ideal = a.quotient(keys[x ^ y] for x, y in product(range(8), repeat=2))
            self.assertEqual(bank.labels, ideal)
            for i, s in enumerate(bank.labels):
                for gates, values in zip(bank.probes, bank.values):
                    self.assertEqual(1-2*a.run(gates, a.unpack(i, 6)), values[s])

    def test_incompatible_with_symmetry(self):
        with self.assertRaises(ValueError):
            a.synthesize(1, [1, 1, 0, 1])

    def test_full_transfer(self):
        results = data("transfer")
        self.assertEqual(clean(transfer.study()), results)
        for entry in results["fits"]:
            self.assertEqual(entry["correct"], entry["streams"])
            self.assertEqual(entry["reachable"], entry["k"])
            self.assertTrue(entry["scrambled_rejected"])
            self.assertEqual(entry["base_regressions"], 0)
            self.assertEqual(entry["old_tests"], 1)

    def test_sqlite_replica(self):
        self.assertEqual(clean(replicas.study()), data("replicas"))
        for x, y in product(range(4), repeat=2):
            bits = a.unpack(x*4+y, 4)
            self.assertEqual(replicas.slow(bits), int(x.bit_count() == y.bit_count()))


class OneBitTests(unittest.TestCase):
    def test_moments(self):
        for check in data("audit")["checks"]:
            self.assertEqual(audit.verify(check["k"]), check)
            self.assertEqual(check["dual_ratio"], 1.)

    def test_actual_estimator(self):
        for k in range(1, 8):
            weights, _, _, dual = audit.design(k)
            self.assertAlmostEqual(sum(weights), 1)
            self.assertGreaterEqual(min(weights), 0)
            detector = audit.Detector(k)
            for j in range(k+1):
                first = second = 0.
                for xs in product(range(2), repeat=k+1):
                    state = 0
                    for i in range(k):
                        state = audit.value(i, state, xs[i])
                        v = detector.settle(i, state, int(state == xs[j]))
                        first += weights[i]*v/(2**(k+1))
                        second += weights[i]*v*v/(2**(k+1))
                self.assertAlmostEqual(first, float(j < k))
                self.assertAlmostEqual(second, sum(dual)**2)

    def test_xor_is_not_a_copy(self):
        d = audit.Detector(2)
        vals = [d.settle(1, a | b, int((a | b) == (a ^ b))) for a, b in product(range(2), repeat=2)]
        # In a two-source XOR, neither variable is individually predictive.
        # The nonlinear gate may nevertheless give a spurious coverage value.
        self.assertAlmostEqual(sum(vals)/4, 1.)
        self.assertAlmostEqual(sum(d.settle(1, a | b, int((a | b) != (a ^ b)))
                                   for a, b in product(range(2), repeat=2))/4, -1.)

    def test_unknown_operator_and_capacity(self):
        env = worlds.Workload("sql", 31002)
        with self.assertRaises(learn.Unresolved):
            learn.learn(env.anchors(), 5, env.lab, cap=2)
        with self.assertRaises(learn.Unresolved):
            learn.learn(env.anchors(), 5, lambda *args: False)

    def test_affine_extrapolation(self):
        for name in ("sql", "deque"):
            item = study.experiment(name, 31000)
            self.assertEqual(clean(item), next(x for x in data("study") if x["name"] == name))
            env = worlds.Workload(name, 31000)
            m = learn.Program(**item["program"])
            for i in range(512):
                n = i % 128+1
                w = worlds.random_route(env, n, 4*i+10)
                # A separate reference using integer origin identifiers.
                refs = []
                for j, op in enumerate(w):
                    r = env.roles[op]
                    if name == "sql":
                        if r == 0:
                            if refs:
                                refs[0] = j
                            else:
                                refs.append(j)
                        elif r == 1:
                            refs.insert(1, refs[0])
                        elif r == 2:
                            refs[0] = refs[1]
                        elif r == 3:
                            refs.pop(1)
                    elif r == 0:
                        refs.insert(0, j)
                    elif r == 1:
                        refs.pop(0)
                    elif r == 2:
                        refs[0] = j
                    elif r == 3:
                        refs[0], refs[1] = refs[1], refs[0]
                    else:
                        refs.insert(0, refs[0])
                self.assertEqual(m.explain(w), refs[0])
