"""Synthetic questions only. Both dataset loaders are replaced before grading."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

try:
    from experiments.delivery_credit import score
    from experiments.exchange.grade import evaluate
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy"}:
        raise
    raise unittest.SkipTest(f"Exchange grading requires {exc.name}") from exc


IDS = list(reversed(range(12)))


def matrix(slot=0, column=0, peak=1.0):
    result = [[-2.0] * 7 for _ in range(2)]
    result[slot][column] = peak
    return result


def entry(**scores):
    return dict(ids=IDS.copy(), scores=scores)


def question(offset, *ranks, test=True, packet=0):
    gold = {IDS[r - 1] for r in ranks}
    return score._Question(offset, packet, gold, [1] * 12, 0.0, test,
                           [str(i) for i in range(12)], {i: f"{offset}/{i}" for i in gold})


def packets(n):
    return [dict(docs=["x"] * 12, lengths=[12], queries=["q"] * n)]


def grade(rows, entries, controls, split="lme", native=None):
    original = deepcopy(entries)
    with (patch.object(score, "_lme", return_value=(rows, native)) as lme,
          patch.object(score, "_beam", return_value=(rows, None)) as beam,
          patch.object(score, "BEAM_REFS")):
        report = evaluate(split, packets(len(entries)), entries, controls)
        (lme if split == "lme" else beam).assert_called_once()
        (beam if split == "lme" else lme).assert_not_called()
    if original != entries:
        raise AssertionError("Predictions mutated during grading")
    return json.loads(json.dumps(report, allow_nan=False))


class ExchangeGrades(unittest.TestCase):
    def test_legal_swaps_gate_ties_and_original_offsets(self):
        rows = [question(0, 4, 6), question(1, 5), question(2, 1, 6),
                question(3, 3, 7), question(4, 6, 7), question(5, 1),
                question(7, 7, test=False)]
        rows[1].hashes[IDS[4]] = rows[0].hashes[IDS[3]]
        tie = matrix(0, 1)
        tie[1][0] = tie[0][2] = 1.0
        proposals = [matrix(1), matrix(1), matrix(peak=0.0), tie, matrix(),
                     matrix(peak=-1.0), matrix(), matrix(0, 1)]
        entries = [entry(j=m, ctrl=matrix()) for m in proposals]
        report = grade(rows, entries, {"j": ["ctrl"]})
        self.assertEqual((report["questions"], report["clusters"]), (8, 5))
        self.assertEqual(report["audit"]["test"], dict(n=6, repairable=3, damageable=1))
        self.assertEqual(report["audit"]["official"]["repairable"], 4)
        cross, j = report["test"]["cross"], report["test"]["j"]
        self.assertEqual((cross["correct"], cross["selected"]), (2, 0))
        self.assertEqual((j["correct"], j["selected"], j["gain"], j["loss"]), (3, 4, 2, 1))
        self.assertEqual(report["official"]["j"]["correct"], 4)
        multi = report["subsets"]["test"]["multi"]["j"]
        self.assertEqual((multi["n"], multi["correct"], multi["selected"]), (4, 2, 3))
        self.assertEqual(report["pairs"]["j"]["cross"]["clusters"], 5)

    def test_author_order_and_budget_stop(self):
        row = question(0, 12)
        row.sizes[IDS[4]] = 1024
        orders = []

        def native(order, gold, names, k):
            self.assertEqual(k, 5)
            self.assertEqual(gold, [str(IDS[11])])
            self.assertEqual(names, row.ids)
            orders.append(order)
            if IDS[11] not in order:
                return 0, 0, 0.0
            return 1, 1, score.WEIGHTS[order.index(IDS[11])]

        report = grade([row], [entry(j=matrix(0, 6))], {"j": []}, native=native)
        self.assertEqual(report["native_evaluations"], 15)
        self.assertEqual(orders, [IDS[:5]] + [IDS[:slot] + [i] + IDS[slot + 1:5]
                                             for slot in (3, 4) for i in IDS[5:]])
        j = report["test"]["j"]
        self.assertEqual((j["any"], j["all"], j["ndcg"]), (1, 1, 0.5))
        self.assertEqual((j["bytes_total"], j["budgets"]["1024"]["bytes_total"]), (1032, 7))
        self.assertEqual(j["budgets"]["1024"]["all"], 1.0)
        self.assertEqual(report["subsets"]["test"]["multi"], {})

    def test_same_incoming_forces_ejection_within_the_fixed_column(self):
        rows = [question(0, 4, 6), question(1, 5, 6), question(2, 4, 5)]
        ctrl = matrix(0, 4)
        ctrl[1][0] = 0.0
        entries = [entry(j=matrix(), ctrl=ctrl), entry(j=matrix(1, peak=-0.5), ctrl=matrix(1, 4)),
                   entry(j=matrix(1, 1), ctrl=matrix())]
        report = grade(rows, entries, {"j": ["ctrl"]})
        self.assertEqual(report["test"]["ctrl"]["correct"], 0)
        fixed = report["same_incoming"]["j"]
        for key, n, count in (("selected", 2, 1), ("all", 3, 2)):
            result = fixed[key]
            self.assertEqual((result["n"], result["oracle_correct"]), (n, count))
            self.assertEqual(result["methods"]["ctrl"]["correct"], count)
            self.assertEqual(result["methods"]["j"]["loss"], 1)
            self.assertEqual(result["pairs"]["ctrl"]["loss"], count)
            self.assertNotIn("cross", result["methods"])

    def test_forced_uses_test_only_breaks_ties_by_offset_and_ignores_sign(self):
        rows = [question(21, 6, test=False), question(19, 6)]
        rows += [question(i, 1) for i in range(18, 0, -1)] + [question(0, 5)]
        entries = [entry(j=matrix(1, peak=-1.0), ctrl=matrix()) for _ in range(22)]
        for i in (19, 20, 21):
            entries[i]["scores"]["j"] = matrix(1, peak=-0.25)
        report = grade(rows, entries, {"j": ["ctrl"]})
        empty = report["same_incoming"]["j"]["selected"]
        self.assertEqual((empty["n"], empty["pairs"], empty["methods"]["j"]["all"]), (0, {}, None))
        self.assertEqual(report["test"]["j"]["selected"], 0)
        forced = report["forced"]
        for p, n in zip(("5", "10", "20", "50", "100"), (1, 2, 4, 10, 20), strict=True):
            self.assertEqual({m["selected"] for m in forced[p].values()}, {n})
            self.assertEqual(forced[p]["j"]["gain"], 1)
            self.assertEqual(forced[p]["j"]["loss"], int(n >= 2))
        self.assertEqual(forced["5"]["ctrl"]["gain"], 0)
        self.assertEqual(forced["100"]["ctrl"]["gain"], 1)

    def test_holm_families_and_beam_groups(self):
        rows = [question(i, 6, packet=i // 4) for i in range(8)]
        entries = [entry(a=matrix(), b=matrix(0, int(i >= 6)), c=matrix(0, 1), d=matrix(0, 2))
                   for i in range(8)]
        controls = {"a": ["c", "d"], "b": ["c"]}
        lme = grade(rows, entries, controls)
        self.assertEqual(lme["pairs"]["a"]["cross"]["p"], 2 / 256)
        self.assertNotIn("holm_p", lme["pairs"]["a"]["c"])
        self.assertEqual(lme["primary"]["a"]["holm_p"], 4 / 256)
        self.assertEqual(lme["mechanism"]["a"]["c"]["holm_p"], 6 / 256)
        self.assertEqual(lme["mechanism"]["b"]["c"]["holm_p"], 2 / 64)
        beam = grade(rows, entries, controls, split="beam")
        self.assertEqual(beam["clusters"], 2)
        self.assertEqual(beam["pairs"]["a"]["cross"]["p"], 0.5)
        self.assertFalse({"official", "primary", "mechanism"} & beam.keys())

    def test_rejects_malformed_inputs_before_loading_references(self):
        valid = entry(j=matrix(), ctrl=matrix())
        invalid = [
            dict(valid, ids=IDS[:-1]), dict(valid, ids=[*IDS[:11], 11]),
            dict(valid, ids=[*IDS[:11], 12]), dict(valid, ids=[*IDS[:11], False]),
            entry(cross=matrix(), j=matrix()), entry(j=[[0.0] * 7]), entry(j=[[0.0] * 6] * 2),
            *[entry(j=matrix(peak=x)) for x in (True, 1, "1", float("inf"), float("nan"))],
        ]
        with patch.object(score, "_lme", side_effect=AssertionError("Loaded references")):
            for bad in invalid:
                with self.subTest(entry=bad), self.assertRaises(ValueError):
                    evaluate("lme", packets(1), [bad], {"j": []})
            for controls in ({}, {"j": ["absent"]}, {"j": ["j"]}, {"x": []}, {"j": ["ctrl"] * 2}):
                with self.subTest(controls=controls), self.assertRaises(ValueError):
                    evaluate("lme", packets(1), [valid], controls)
            for entries in ([valid], [valid, entry(j=matrix())]):
                with self.assertRaises(ValueError):
                    evaluate("lme", packets(2), entries, {"j": []})
            with self.assertRaises(ValueError):
                evaluate("other", packets(1), [valid], {"j": []})
