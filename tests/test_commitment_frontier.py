"""Pure Python checks of observable cursor, capacity and paired score reports."""
from collections import Counter
import csv
from itertools import permutations
import json
from math import comb
import unittest

from experiments.frontier import policy as f
from experiments.frontier.audit import ROOT, simulate
from experiments.frontier.run import holm


class TestFrontier(unittest.TestCase):
    def test_reachable_sizes(self):
        # After p successful pairs there can be at most 26-p active ranks.
        for p in range(26):
            for d in range(1, min(13, 26-p)+1):
                for old in (True, False):
                    for cap in (f.TOTAL//3, 2*f.TOTAL//3, 15*f.TOTAL//16):
                        spec = f.book(d, cap, old)
                        self.assertLessEqual(spec.states, cap)
                        self.assertGreaterEqual(spec.states, f.volume(d, spec.normal))
                        if old and d > 1:
                            self.assertLessEqual(f.pending_only(d, spec.normal, cap).states, cap)
                    front = f.book(d, 15*f.TOTAL//16, old).states
                    for one in (0, f.TOTAL//3, 2*f.TOTAL//3, front):
                        v = 2*p+1
                        loop = f.book(d, (f.TOTAL-one)//v, False)
                        self.assertLessEqual(one+v*loop.states, f.TOTAL)
        self.assertEqual(f.book(13, 2*f.TOTAL//3, False), (7, 6, 10722926, False))
        self.assertEqual(f.book(13, 2*f.TOTAL//3, True), (7, 5, 10774682, False))
        self.assertEqual(f.book(13, 15*f.TOTAL//16, True).states, 15241562)

    def test_all_full_window_mates(self):
        d = 5
        letters = tuple(range(d))
        # Force both versions of a full length-three commitment.
        for cap in (100, 160):
            spec = f.book(d, cap, False)
            self.assertEqual(spec.normal, 3)
            self.assertEqual(spec.full, cap == 160)
            for word in permutations(letters, 4):
                for i,y in enumerate(word[:-1]):
                    code, _ = f.send_new(word, letters, y, spec)
                    self.assertLess(code, spec.states)
                    survivors, j = f.read_new(code, letters, y, spec)
                    self.assertEqual(j, len(word)-i)
                    expected = word[:i]+word[i+1:]
                    self.assertEqual(survivors, expected[-spec.pending:])

    def test_visible_old_and_ambiguous_old(self):
        def prefix(values, reuse):
            memory = reward = None
            board = [13]*52
            fixed = board.copy()
            for i, letter in enumerate(values):
                a, memory, _ = f.act("old", memory, tuple(board), reward, reuse=reuse)
                self.assertEqual(a, i)
                if i % 2 == 0:
                    board, reward = fixed.copy(), 0
                else:
                    reward = 1 if values[i-1] == letter else -1
                board[i] = ord(letter)-ord("A")
                if reward > 0:
                    fixed = board.copy()
            a, memory, label = f.act("old", memory, tuple(board), reward, reuse=reuse)
            self.assertEqual(a, 0)
            fixed[a] = 0
            a, memory, event = f.act("old", memory, tuple(fixed), 0, reuse=reuse)
            self.assertEqual((a, event), (len(values)-1, "cash"))
            saved = f.unrank(int.from_bytes(memory, "little"), tuple(range(1, 13)))
            return label, saved

        self.assertEqual(prefix("ABCDEFGGHA", False), ("pay_old", (2, 3, 4, 5, 7)))
        self.assertEqual(prefix("ABCDEFGGHA", True), ("visible_old", (1, 2, 3, 4, 5, 7)))
        self.assertEqual(prefix("ABCA", True), ("pay_old", (1, 2)))

    def test_short_deck_and_invalid_state(self):
        deck = (0, 1, 2, 0, 3, 1, 3, 2)
        a, b = [simulate(deck, 2, 128, m, Counter()) for m in ("same_new", "same_old")]
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            f.act("front", bytes(4), (13,)*52, 0)

    def test_pair_tables(self):
        self.assertEqual(holm(dict(a=.03,b=.01,c=.06)), dict(b=.03,a=.06,c=.06))
        for base in ("native", "stress", "control"):
            report = json.loads((ROOT / (base+".json")).read_text(encoding="utf8"))
            with (ROOT / ("pairs.csv" if base == "native" else base+".csv")).open() as src:
                rows = list(csv.DictReader(src))
            start = report["start"]
            self.assertEqual([int(r["seed"]) for r in rows], list(range(start,start+2048)))
            for m, data in report["methods"].items():
                if m.startswith("same_"):
                    continue
                self.assertEqual(sum(int(r[m+"_complete"]) for r in rows), data["successes"])
                self.assertAlmostEqual(sum(float(r[m+"_ticks"]) for r in rows)/52/len(rows),
                                       data["return"])
            for label, comp in report["comparisons"].items():
                if base == "native":
                    a,b = "front",label
                elif base == "stress":
                    a,b = label,label.replace("front","old")
                else:
                    a,b = label.split("-")
                diffs = [int(r[a+"_complete"])-int(r[b+"_complete"]) for r in rows]
                self.assertEqual((diffs.count(1),diffs.count(-1)), (comp["repaired"],comp["harmed"]))
                self.assertAlmostEqual(sum(diffs)/len(rows),comp["completion"]["mean"])
                if base == "native" and label in ("extra", "ordinal", "old"):
                    n = diffs.count(1)+diffs.count(-1)
                    tail = sum(comb(n,k) for k in range(diffs.count(-1)+1))
                    self.assertLess(2*tail/2**n, .05/3)

    def test_offline_intervention(self):
        report = json.loads((ROOT / "trace.json").read_text(encoding="utf8"))
        with (ROOT / "control.csv").open(encoding="ascii") as src:
            cases = {int(r["seed"]):r for r in csv.DictReader(src)}
        events = report["events"]
        self.assertEqual(len({c["seed"] for c in events}), 77)
        for c in events:
            r = cases[c["seed"]]
            self.assertEqual(c["gain"], int(r["tight_front_complete"])-int(r["shared_complete"]))
            self.assertEqual(c["ticks"][:2], [int(r["tight_front_ticks"]),int(r["shared_ticks"])])
            self.assertEqual(c["swap_step"], 2*(c["step"]//2))
        self.assertEqual(sum(c["one_change_gain"] for c in events), 11)
        self.assertEqual([c["gain"] for c in events], [c["one_change_gain"] for c in events])
        self.assertEqual(sum(c["ticks"][0]-c["ticks"][2] for c in events),
                         report["first_change"]["net_ticks"])

    def test_first_loss_and_common_survivors(self):
        projected = json.loads((ROOT / "projection.json").read_text(encoding="utf8"))
        data = json.loads((ROOT / "loss.json").read_text(encoding="utf8"))
        rows = {r["seed"]:r for r in projected["events"] if r["source"] == "known"}
        self.assertEqual(len(rows),47)
        self.assertEqual(set(rows), {r["seed"] for r in data["events"]})
        delays = Counter()
        for event in data["events"]:
            row = rows[event["seed"]]
            self.assertEqual(row["removed"],0)
            self.assertEqual(row["relation"],"one_item")
            self.assertEqual(row["known_short"],row["actual"])
            self.assertTrue(event["exact"] and event["deletion_recreates_fork"])
            self.assertEqual(event["ticks"],row["projected"])
            self.assertEqual(event["complete"],row["projected_complete"])
            self.assertLess(event["removal"],event["decision"])
            delays[event["removal"]-event["written_at"]] += 1
        self.assertEqual(delays, {0:39,1:8})
