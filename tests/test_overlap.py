import itertools
import json
import os
from pathlib import Path
import random
import unittest

from experiments.overlap.audit import paired, renamed
from experiments.overlap.compile import harms_field, learn, read_decoder, score, write_decoder
from experiments.overlap.controls import select
from experiments.overlap.credit import Bank, Receipt, cost, encode_program, issue, load_program
from experiments.overlap.events import extract
from experiments.overlap.study import run


def oracle(stream, rules, cap):
    """Slow independent order, enumerating occurrences even of evicted values."""
    best = {}
    for i, (p, v) in enumerate(stream):
        t = rules.get(p, 127)
        key = abs(t), -i if t > 0 else i
        best[v] = min(best.get(v, key), key)
    rows = []
    for v in sorted(best, key=best.get):
        cap -= cost(v)
        if cap < 0:
            break
        rows.append((best[v][0], v))
    return rows


class OverlapTests(unittest.TestCase):
    def test_barrier(self):
        bank = Bank({1: -1}, 7)
        bank.put(1, "123456")
        bank.put(1, "abc")
        self.assertEqual(bank.cells, [])
        bank = Bank({1: 1}, 7)
        bank.put(1, "123456")
        bank.put(1, "abc")
        self.assertEqual(bank.cells, [(1, "abc")])

    def test_opaque_relabel(self):
        stream = [(1, "xyz"), (2, "xxy"), (3, "xyz"), (1, "ooo")]
        key = [((11, 55), "xyz")]
        a = issue(stream, key)
        b = issue([(p, v[::-1]) for p, v in stream], [((11, 55), "zyx")])
        self.assertEqual(a.packet(), b.packet())
        self.assertEqual(a, Receipt.unpack(a.packet()))
        self.assertEqual(Receipt.unpack(a.packet()).resolve({1: 1, 3: -2}),
                         ((10, 1, 1),))

    def test_random_cold(self):
        rng = random.Random(240)
        data = ["abc", "abcde", "中中文", "long"*6, "γγγ", "äöü", "AAAB"]
        for _ in range(180):
            stream = [(rng.randrange(5), rng.choice(data)) for _ in range(35)]
            labels = list(dict.fromkeys(v for _, v in stream))
            receipt = issue(stream, [((i, i), v) for i, v in enumerate(labels)])
            restored = Receipt.unpack(receipt.packet())
            self.assertEqual(receipt, restored)
            for _ in range(7):
                rules = {p: rng.choice([1, -2, 3]) for p in range(rng.randrange(6))}
                budget = rng.randrange(1, 80)
                bank = Bank(rules, budget)
                for p, v in stream:
                    bank.put(p, v)
                    bank = Bank.restore(rules, budget, bank.dump())
                self.assertEqual(bank.cells, oracle(stream, rules, budget))
                marks = restored.resolve(rules)
                self.assertEqual(marks, restored.resolve(rules, depth=len(rules)))
                for v, (w, t, j) in zip(labels, marks):
                    self.assertEqual(w <= budget, any(x == v for _, x in bank.cells))
                    if w <= budget:
                        self.assertEqual([x for tier, x in bank.cells if t == tier][j], v)

    def test_every_lower_order_can_miss(self):
        for n in range(2, 7):
            def learn(parity):
                stream = []
                for mask in range(1 << n):
                    if mask.bit_count() % 2 == parity:
                        stream.extend((i, f"v{mask:03d}") for i in range(n) if mask & (1 << i))
                return issue(stream+[(99, "gold")], [((1, 2), "gold")])
            a, b = learn(0), learn(1)
            for k in range(n+1):
                for group in itertools.combinations(range(n), k):
                    rules = {p: 1 for p in group}
                    self.assertEqual(a.resolve(rules) == b.resolve(rules), k < n)

    def test_parse_and_expire(self):
        traj = [{"role": "tool", "name": "strange", "content": '{"xyz":["αβγ"]}'},
                {"role": "assistant", "tool_calls": [{"function": {"name": "op",
                 "arguments": {"mystery": "αβγ"}}}]},
                {"role": "tool", "name": "op", "content": "excluded"}]
        p = extract({"traj": traj, "reward": 1}, 0, {})
        self.assertEqual([v for _, v in p.stream], ["αβγ"])
        self.assertEqual([v for _, v in p.demand], ["αβγ"])
        reader = {23: (1, 0), 18: (127, 31)}
        self.assertEqual(read_decoder(write_decoder(reader)), reader)
        self.assertEqual(load_program(encode_program(((False, (7,)), (True, (8, 9))))),
                         {7: -1, 8: 2, 9: 2})

    def test_hidden_harm(self):
        original = [((True, False), (True, True))]
        changed = [((True, True), (True, False))]
        diff = paired(original, changed)
        self.assertEqual((diff["filled_jobs_loss"], diff["filled_loss_in_failed_pairs"],
                          diff["filled_gain"]), (0, 1, 1))

    def test_gate_and_protection(self):
        data = []
        for i in range(8):
            stream = [(4, "cats"), (5, "dogs"), (4, str(i)*8)]
            field = (1+i//4, 3)
            demand = [(field, "cats" if i % 2 else "dogs")]
            data.append(issue(stream, demand))
        flags = [True, False, False, False, True, True, True, False]
        subset = select(data, flags, random.Random(16), True)
        self.assertEqual([item.slots[0][0] for item in subset],
                         [(1, 3), (2, 3), (2, 3), (2, 3)])
        start = ((True, (5,)),)
        history, _, _ = learn(data, start=start, protect="fields")
        self.assertEqual(history[0], score(data, start))
        self.assertFalse(harms_field(data, history[0], history[-1]))
        separate = learn(data, singletons=True)[0][-1]
        self.assertTrue(all(len(paths) == 1 for _, paths in separate.program))

    def test_renamed_storage(self):
        def archive(x, y):
            return renamed([(1, x), (2, y), (1, x)], [((7, 8), x)])
        self.assertEqual(archive("cat", "dog"), archive("fox", "hen"))
        self.assertNotEqual(archive("cat", "dog"), archive("cat", "cat"))

    def test_public_audit_totals(self):
        root = Path(__file__).parents[1]/"experiments"/"overlap"
        main, audit, controls = [json.loads((root/f"{name}.json").read_text("utf8"))
                                 for name in ("results", "audit", "controls")]
        for domain, result in main.items():
            budgets = result["primary"]["by_cap"]
            for size, policies in budgets.items():
                for key in ("revised", "separate", "protected"):
                    ex = policies[key]
                    act = audit[domain]["by_cap"][size][key]
                    for metric in ("jobs", "fields", "all_available", "all_filled",
                                   "available", "filled"):
                        self.assertEqual(act[metric], ex[metric])
                    for metric in ("available", "filled"):
                        delta = act[metric+"_gain"]-act[metric+"_loss"]
                        self.assertEqual(ex[metric]-policies["separate"][metric], delta)
            ctrl = controls[domain]["success"]
            ref = budgets["512"]["revised"]
            self.assertEqual(ctrl["complete"], ref["all_filled"])
            self.assertEqual(ctrl["filled"], ref["filled"])
            self.assertEqual(ctrl["available"], ref["all_available"])

    @unittest.skipUnless(os.environ.get("AGENTMEM_TAU_LOGS"), "optional public logs absent")
    def test_reproduce(self):
        actual = run(Path(os.environ["AGENTMEM_TAU_LOGS"]))
        path = Path(__file__).parents[1]/"experiments"/"overlap"/"results.json"
        expected = json.loads(path.read_text("utf8"))
        produced = json.loads(json.dumps(actual))
        # zlib streams can have different byte lengths across library builds.
        for x in (produced, expected):
            for stats in x.values():
                for fold in stats["folds"]:
                    for key in ("stream_bytes", "sealed_bytes"):
                        self.assertGreater(fold["training"].pop(key), 0)
        self.assertEqual(produced, expected)
