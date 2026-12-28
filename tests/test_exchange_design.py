"""Synthetic checks for the shared exchange table and its query-local features."""
from itertools import combinations
import unittest

try:
    import numpy as np
    from experiments.exchange import design
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy"}:
        raise
    raise unittest.SkipTest(f"Exchange design requires {exc.name}") from exc


class ExchangeDesignTests(unittest.TestCase):
    def test_menu_and_deployment_actions(self):
        self.assertEqual(design.KEEP.shape, (70, 4))
        self.assertEqual(set(map(tuple, design.KEEP)), set(combinations(range(8), 4)))
        expected = [sorted(set(range(12)) - set(row)) for row in design.KEEP]
        np.testing.assert_array_equal(design.OPTIONS, expected)
        repeated = np.repeat(design.KEEP[:, None], 8, axis=1)
        np.testing.assert_array_equal(design.MENU[:, :, :4], repeated)
        np.testing.assert_array_equal(design.MENU[:, :, 4], expected)
        # Every reachable five-set contains at least four of the first eight.
        reachable = {row for row in combinations(range(12), 5) if row[3] < 8}
        self.assertEqual(design.UNIQUE, reachable)
        for row, outgoing in enumerate((3, 4)):
            kept = set(range(5)) - {outgoing}
            self.assertEqual(set(design.KEEP[row]), kept)
            self.assertEqual(design.OPTIONS[row].tolist(), [outgoing, *range(5, 12)])
            self.assertEqual(set(design.MENU[row, 0]), set(range(5)))
            for slot, incoming in enumerate(range(5, 12), 1):
                self.assertEqual(set(design.MENU[row, slot]), kept | {incoming})

    def test_all_nonempty_supports_and_outside_evidence(self):
        # Replay each fill by direct set inclusion, independently of MENU and targets.
        fills = [set(row) | {item} for row in design.KEEP
                 for item in sorted(set(range(12)) - set(row))]
        supports = [set(row) for size in range(1, 13) for row in combinations(range(12), size)]
        supports.extend([{-1}, {12}, {0, 3, 12}, {4, 11, -1}, {0, 49}])
        for gold in supports:
            hits = np.array([gold <= fill for fill in fills], dtype=np.int8).reshape(70, 8)
            label, covered, needed = design.targets(gold)
            membership = np.array([i in gold for i in range(12)])
            self.assertTrue(np.array_equal(needed, membership[design.OPTIONS]), gold)
            self.assertTrue(np.array_equal(covered, hits.all(axis=1)), gold)
            tied = hits.all(axis=1) | ~hits.any(axis=1)
            self.assertTrue(np.array_equal(label == 8, tied), gold)
            winner = (label[:, None] == np.arange(8)).astype(np.int8)
            self.assertTrue(np.array_equal(winner + covered[:, None], hits), gold)
            # Dropping the shared all-success term preserves every signed gain.
            actual = hits[:, :, None] - hits[:, None, :]
            implied = winner[:, :, None] - winner[:, None, :]
            self.assertTrue(np.array_equal(implied, actual), gold)
        with self.assertRaises(ValueError):
            design.targets([])


class ExchangeFeaturesTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(39)
        self.ids = rng.permutation(12)
        self.z = np.linspace(4, -3, 12)
        basic = rng.normal(size=(12, 10))
        self.data = (basic, self.ids // 3, rng.random((12, 12)), np.arange(12))
        self.words = {key: rng.random((12, 12)) for key in
                      ("link", "control", "random_control", "shuffle")}
        self.words["idf"] = np.array([1., 3.])
        self.words["qhit"] = np.zeros((12, 2), dtype=bool)
        self.words["qhit"][[3, 5], 0] = True
        self.words["qhit"][[6, 8], 1] = True

    def test_features_use_shared_rows_and_ignore_legacy_channels(self):
        train = design.features(self.ids, self.z, self.data, self.words, training=True)
        x, base, context = train
        self.assertEqual(x.shape, (70, 8, 17))
        self.assertEqual(base.shape, (70, 8))
        self.assertEqual(context.shape, (70, 6))
        np.testing.assert_array_equal(x[:, :, :6], self.data[0][design.OPTIONS, :6])
        np.testing.assert_array_equal(base, self.z[design.OPTIONS] / 2)
        # Item 3 already covers the first term only in the second deployment row.
        np.testing.assert_array_equal(x[:2, :3, 11], [[.25, .25, .75], [0., 0., .75]])
        np.testing.assert_array_equal(context[:2, -1], [1., .75])
        predict = design.features(self.ids, self.z, self.data, self.words, training=False)
        basic = self.data[0].copy()
        basic[:, 6:] = np.nan
        altered = design.features(self.ids, self.z, (basic, *self.data[1:]), self.words, training=True)
        for full, first, changed in zip(train, predict, altered, strict=True):
            self.assertTrue(np.isfinite(full).all())
            np.testing.assert_array_equal(first, full[:2])
            np.testing.assert_array_equal(changed, full)

    def test_reordering_non_core_candidates_only_permutes_their_features(self):
        # Items 8..11 occupy the last four option slots in every row.
        order = np.array([*range(8), 11, 9, 8, 10])
        slots = [0, 1, 2, 3, 7, 5, 4, 6]
        basic, groups, sim, costs = self.data
        pairs = np.ix_(order, order)
        data = basic[order], groups[order], sim[pairs], costs[order]
        words = self.words.copy()
        words["qhit"] = words["qhit"][order]
        for key in ("link", "control", "random_control", "shuffle"):
            words[key] = words[key][pairs]
        x, base, context = design.features(self.ids, self.z, self.data, self.words, training=True)
        reordered = design.features(self.ids[order], self.z[order], data, words, training=True)
        np.testing.assert_array_equal(reordered[0], x[:, slots])
        np.testing.assert_array_equal(reordered[1], base[:, slots])
        np.testing.assert_array_equal(reordered[2], context)

    def test_empty_question_terms_have_zero_mass(self):
        for n in (0, 2):
            words = dict(self.words, idf=np.zeros(n), qhit=self.words["qhit"][:, :n])
            with np.errstate(all="raise"):
                x, _, context = design.features(self.ids, self.z, self.data, words, training=True)
            np.testing.assert_array_equal(x[:, :, 11], 0.)
            np.testing.assert_array_equal(context[:, -1], 0.)


if __name__ == "__main__":
    unittest.main()
