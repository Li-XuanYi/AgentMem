"""Synthetic checks for the W1 writer. No encoder or benchmark data needed."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from experiments.fragment_index import probe


NAMES = {"w1", "w1_uniform", "w1_semantic", "w1_lexical", "w1_shuffle", "w1_matched"}


def unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def exhaustive(x, views, baseline, weights):
    """Independent direct dot products for every cut and both views."""
    n = len(x)
    pairs, scores = [], []
    for cut in range(1, n):
        directions = []
        for side in (slice(None, cut), slice(cut, None)):
            w = weights[side]
            total = (w[:, None] * x[side]).sum(0) if w.any() else x[side].sum(0)
            directions.append(unit(total))
        pair = np.stack(directions)
        local = (views @ pair.T).max(axis=-1)
        scores.append(weights @ (local - baseline).min(axis=1))
        pairs.append(pair)
    ties = [i for i, score in enumerate(scores) if max(scores) - score <= 1e-12]
    best = min(ties, key=lambda i: (abs(2 * (i + 1) - n), i))
    return pairs[best]


@unittest.skipIf(np is None, "NumPy is optional for the fragment experiment")
class FragmentProbeTest(unittest.TestCase):
    def test_distinct_token_coverage_and_frequency_are_different(self):
        gaps, stats = probe._lexical_features(["A1 A1 A1 S-t S", "s b", " !!!  "])
        np.testing.assert_allclose(gaps, [[0.5, 2 / 3], [0, 1], [0, 0]])
        np.testing.assert_allclose(stats[:, 0], np.log1p([5, 2, 1]))
        np.testing.assert_allclose(stats[:, 1], np.log(2) * np.array([5 / 3, 1.5, 0]))

    def test_permutations_are_deterministic_and_have_no_fixed_points(self):
        for n in range(2, 13):
            chunks = [str(i) for i in range(n)]
            stats = np.zeros((n, 2))
            orders = probe._permutations(chunks, stats)
            np.testing.assert_array_equal(orders, probe._permutations(chunks, stats))
            for order in orders:
                np.testing.assert_array_equal(np.sort(order), np.arange(n))
                self.assertTrue((order != np.arange(n)).all())

    def test_matching_pairs_and_nearest_insertion(self):
        chunks = ["a", "b", "c", "d", "e"]
        stats = np.array([[1, 1], [3, 1], [1, 1], [3, 1], [1.1, 1]])
        _, even = probe._permutations(chunks[:4], stats[:4])
        np.testing.assert_array_equal(even, [2, 3, 0, 1])
        _, odd = probe._permutations(chunks, stats)
        np.testing.assert_array_equal(odd[[1, 3]], [3, 1])
        self.assertEqual(set(odd[[0, 2, 4]]), {0, 2, 4})

    def test_optimized_search_agrees_with_direct_scoring(self):
        chunks = ["a s a q", "a b s b", "c c r d", "d s b c", "x y z s"]
        lexical = np.array([[0, 0.5], [0, 0], [0.5, 0], [0, 0], [1, 0.5]])
        _, features = probe._lexical_features(chunks)
        shuffled, matched = probe._permutations(chunks, features)
        rng = np.random.default_rng(59)
        for _ in range(8):
            matrices = rng.normal(size=(3, 5, 384)).astype(np.float32)
            matrices /= np.linalg.norm(matrices, axis=-1, keepdims=True)
            matrices.setflags(write=False)
            x, odd, even = matrices.astype(np.float64)
            views = np.stack((odd, even), axis=1)
            baseline = views @ unit(x.sum(0))
            semantic = 1 - baseline
            joint = (semantic * lexical).mean(1)
            weights = {
                "w1": joint,
                "w1_uniform": np.ones(5),
                "w1_semantic": semantic.mean(1),
                "w1_lexical": lexical.mean(1),
                "w1_shuffle": joint[shuffled],
                "w1_matched": joint[matched],
            }
            result = probe.directions(chunks, *matrices)
            self.assertEqual(set(result), NAMES)
            for name, pair in result.items():
                with self.subTest(name=name):
                    self.assertEqual(pair.shape, (2, 384))
                    self.assertEqual(pair.dtype, np.float32)
                    expected = exhaustive(x, views, baseline, weights[name])
                    np.testing.assert_allclose(pair, expected, atol=1e-7)

    def test_zero_weights_and_ties_choose_floor_midpoint(self):
        x = np.eye(5, 384, dtype=np.float32)
        zero = np.zeros_like(x)
        result = probe.directions(["repeat"] * 5, x, zero, zero)
        expected = np.stack((unit(x[:2].sum(0)), unit(x[2:].sum(0))))
        for pair in result.values():
            np.testing.assert_allclose(pair, expected)

    def test_singleton_empty_content_and_cancelling_vectors(self):
        x = np.eye(1, 384, dtype=np.float32)
        zero = np.zeros_like(x)
        for pair in probe.directions([""], x, zero, zero).values():
            np.testing.assert_array_equal(pair, np.vstack((x, x)))
        for pair in probe.directions([""], zero, zero, zero).values():
            np.testing.assert_array_equal(pair, np.zeros((2, 384)))
        x = np.vstack((x, -x, x, -x))
        result = probe.directions([""] * 4, x, x, x)
        for name, pair in result.items():
            # With nonzero weights, cuts 1 and 3 preserve both signs.
            # Empty lexical probes instead force a zero-weight midpoint tie.
            expected = x[:2] if name in ("w1_uniform", "w1_semantic") else np.zeros_like(x[:2])
            np.testing.assert_array_equal(pair, expected)

    def test_invalid_session_or_matrix(self):
        x = np.zeros((1, 384))
        with self.assertRaises(ValueError):
            probe.directions([], x[:0], x[:0], x[:0])
        with self.assertRaises(ValueError):
            probe.directions(["a"], x, x, x[:, :383])
        with self.assertRaises(ValueError):
            probe.directions(["a"], x, x, x + np.inf)
