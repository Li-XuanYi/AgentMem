"""Check the byte-to-byte controller, reports and legal public interface."""
from fractions import Fraction
from itertools import permutations, product
import json
from pathlib import Path
import unittest

from experiments.commitment import policy as p
from experiments.commitment.forward import expected_failures


ROOT = Path(p.__file__).parent / "results"


class TestCommitmentPolicy(unittest.TestCase):
    def test_word_bijections(self):
        alphabet = (2, 3, 6, 8, 9)
        for repeat in (False, True):
            words = product if repeat else permutations
            ix = 0
            for n in range(len(alphabet)+1):
                rows = words(alphabet, repeat=n) if repeat else words(alphabet, n)
                for seq in rows:
                    self.assertEqual(p.rank(seq, alphabet, repeat), ix)
                    self.assertEqual(p.unrank(ix, alphabet, repeat), seq)
                    ix += 1
                self.assertEqual(ix, p.volume(len(alphabet), n, repeat))
        with self.assertRaises(ValueError):
            p.unrank(p.volume(5, 5), alphabet)

    def test_all_layouts_and_offsets(self):
        for width in (3, 4, 5):
            for d in range(1, 14):
                for name in p.MODES:
                    layout = p.layout(name, width, d)
                    self.assertLessEqual(layout.states*52, 256**width)
                    self.assertLessEqual(layout.pending, layout.normal)
                if d == 1:
                    continue
                alphabet = tuple(range(d))
                spec = p.layout("offset", width, d)
                for n, places, _ in p.spans(d, spec.normal, spec.pending):
                    for seq in (alphabet[:n], alphabet[-2::-1][:n]):
                        for distance in range(2, 2+places):
                            token = p.pack_pair(seq, distance, alphabet, d-1, spec)
                            self.assertLess(token, spec.states)
                            pair = p.unpack_pair(token, alphabet, d-1, spec)
                            self.assertEqual(pair, (seq, distance))

    def test_visible_miss_and_next_action(self):
        # Reveal ranks A and B, then new C and second A. Only B,C should
        # survive this commitment. Each call gets fresh immutable bytes.
        for mode in p.MODES:
            board = [13]*52
            a, state, _ = p.act(mode, 3, None, tuple(board), None)
            actions = [a]
            for step, (locations, reward) in enumerate((
                ({0:0}, 0), ({0:0, 1:1}, -1/52), ({2:2}, 0),
                ({2:2, 3:0}, -1/52), ({3 if mode == "offset" else 0:0}, 0),
                ({0:0, 3:0}, 1/26), ({0:0, 3:0, 4:2}, 0),
            )):
                obs = tuple(locations.get(i, 13) for i in range(52))
                a, state, event = p.act(mode, 3, bytes(bytearray(state)), obs, reward)
                self.assertEqual(len(state), 3)
                if step == 3:
                    self.assertEqual(event, "commit")
                actions.append(a)
            pending = [3, 0] if mode == "offset" else [0, 3]
            self.assertEqual(actions, [0, 1, 2, 3]+pending+[4, 2])

    def test_forward_vs_recorded_exact(self):
        for mode, key in (("defer", "defer"), ("eager", "eager"), ("cap13", "capped_13")):
            results = json.loads((ROOT/"exact.json").read_text(encoding="utf8"))
            self.assertEqual(expected_failures(mode),
                             Fraction(results["rules"][key]["expected_failures_exact"]))

    def test_public_results(self):
        report = json.loads((ROOT/"native.json").read_text(encoding="utf8"))
        self.assertEqual(report["episodes"], 512*(3*len(p.MODES)+3))
        self.assertEqual(report["matched_paths"], 1536)
        self.assertEqual(report["eager_paths"], 512)
        for data in report["budgets"].values():
            self.assertEqual(data["means"]["matched"], data["means"]["offset"])
        r = report["reference"]
        self.assertEqual(r["eager"]["return"], report["budgets"]["5"]["means"]["implicit"]["return"])
        self.assertLessEqual(r["cap13"]["clean_max"], 13)

    def test_official_extra_seeds(self):
        try:
            from popgym.envs.concentration import ConcentrationHard
        except ImportError:
            self.skipTest("POPGym optional")
        from experiments.commitment.native import episode
        env = ConcentrationHard()
        try:
            for seed in (11993, 1180):
                for width in (3, 4, 5):
                    a, pairs = episode(env, seed, "offset", width)
                    b, other = episode(env, seed, "matched", width)
                    self.assertEqual((a, pairs), (b, other))
                self.assertEqual(episode(env, seed, "implicit", 5)[1], episode(env, seed, "eager", 0)[1])
        finally:
            env.close()
