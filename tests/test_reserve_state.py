import unittest

try:
    import numpy as np
    from experiments.intervals.credit import Game
    from experiments.intervals.writer import Turn
    from experiments.reserve.learn import examples, successors
    from experiments.reserve.slots import reference
    from experiments.reserve.writer import initial, ranked, recover, run, split, step, unpack
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy", "scipy.stats"}:
        raise
    raise unittest.SkipTest("Optional NumPy and SciPy required") from exc


class StateTests(unittest.TestCase):
    def setUp(self):
        self.turns = [Turn(i, i//10, "甲: "+("记"*(8+11*(i%16)))) for i in range(120)]
        self.w = np.zeros(28, np.float32)
        self.budget = 8192

    def test_recovery_from_bytes_and_stable_ties(self):
        data = initial(self.w, self.budget)
        for i in range(0, len(self.turns), 10):
            data = step(data, self.turns[i:i+10], self.budget)
        w, _, tiers, counts, _, _ = unpack(data)
        self.assertLessEqual(len(data), self.budget)
        order, types, _ = ranked(self.turns, w, "slots", tiers)
        ids, replacements = successors(data)
        self.assertEqual(ids, recover(data))
        for i in order:
            gold = reference(order, types, counts, i)
            self.assertEqual(recover(data, i), gold)
            if i in ids:
                y = replacements[ids.index(i)]
                self.assertEqual(set(gold)-set(ids), set() if y is None else {y})

    def test_teacher_matches_toy_labels(self):
        data, stats = run([self.turns], self.w, self.budget)
        winners, spare = split(data)
        self.assertGreater(len(spare), 0)
        self.assertEqual(stats["visible"]+stats["backup_bytes"]+1024, len(data))
        self.assertEqual(stats["reserved"], 1472)
        k = len(self.turns)
        game = Game.from_scores(np.ones((2, k)), [{0}, {1}])
        samples, info = examples(data, game, 42)
        self.assertEqual(info["winners"], len(winners))
        self.assertTrue(np.array_equal(samples["learn"][1], samples["zero"][1]))
        self.assertEqual(samples["erase"][1][0], 2)

    def test_guards(self):
        data = initial(self.w, self.budget)
        with self.assertRaises(ValueError):
            step(data, [self.turns[0]]*2, self.budget)
        with self.assertRaises(ValueError):
            recover(initial(self.w, self.budget, "raw"))


if __name__ == "__main__":
    unittest.main()
