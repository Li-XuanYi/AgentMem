"""Synthetic packets for J2. No retrieval cache or evidence labels required."""
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("Exchange links require NumPy") from exc

from experiments.exchange.bridge import build


class BridgeTest(unittest.TestCase):
    def test_packet_idf_and_residual_cosine(self):
        docs = ["global"] * 54
        docs[2] = "global ALPHA alpha rare common"
        docs[1] = "global alpha common"
        docs[0] = "global alpha"
        docs[50:] = ["global beta common"] * 4
        ids = np.r_[2, 1, 0, 3:50]
        x = build(docs, "beta ALPHA, alpha?", ids, -np.arange(50))
        self.assertEqual(set(x), {"qhit", "idf", "link", "control",
                                  "random_control", "shuffle", "distance"})
        self.assertTrue(all(isinstance(v, np.ndarray) for v in x.values()))
        self.assertEqual(x["qhit"].dtype, np.bool_)
        self.assertEqual(x["qhit"].shape, (12, 2))
        np.testing.assert_array_equal(x["qhit"][:, 0], np.arange(12) < 3)
        self.assertFalse(x["qhit"][:, 1].any())
        np.testing.assert_allclose(x["idf"], np.log(55 / np.array([4, 5])))
        common, rare = np.log(55 / np.array([7, 2]))
        expected = np.zeros((12, 12))
        expected[0, 0] = expected[1, 1] = 1
        expected[0, 1] = expected[1, 0] = common / np.hypot(common, rare)
        np.testing.assert_allclose(x["link"], expected)

    def test_controls_use_rank_order_and_reference_columns(self):
        # Matching ties across all 38 controls. Residual words encode positions.
        docs = [f"item{i % 12:02}" for i in range(50)]
        ids = np.arange(49, -1, -1)
        x = build(docs[::-1], "", ids, np.zeros(50))
        self.assertEqual(x["qhit"].shape, (12, 0))
        np.testing.assert_array_equal(x["distance"], np.zeros((12, 3)))
        np.testing.assert_allclose(x["shuffle"], np.eye(12))
        nearest = np.zeros((12, 12))
        nearest[:3] = 1 / 3
        np.testing.assert_allclose(x["control"], nearest)
        sampled = np.zeros((12, 12))
        for j in range(12):
            rows = np.random.default_rng(17 + j).choice(9, 3, replace=False)
            sampled[rows, j] = 1 / 3
        np.testing.assert_allclose(x["random_control"], sampled)

    def test_standardized_matching_and_utf8(self):
        i = np.arange(50)
        docs = [f"item{k % 12:02}" + (" ab" if k % 2 else "")
                + (" cd" if k % 5 else "") + "雪" * (k % 7) for k in i]
        z = -np.square(i / 50)
        x = build(docs, "ab cd", i, z)
        ab, cd = np.log(51 / np.array([26, 41]))
        coverage = ((i % 2) * ab + (i % 5 != 0) * cd) / (ab + cd)
        length = np.log(6 + 3 * ((i % 2) + (i % 5 != 0) + i % 7))
        values = np.column_stack([coverage, length, z])
        std = values.std(axis=0)
        for j in range(12):
            d = np.linalg.norm((values[12:] - values[j]) / std, axis=1)
            match = np.argsort(d, kind="stable")[:3]
            np.testing.assert_allclose(x["distance"][j], d[match])
            np.testing.assert_allclose(x["control"][:, j],
                                       np.bincount(match % 12, minlength=12) / 3)

    def test_no_usable_terms(self):
        for doc, query in [("", ""), ("same", "same")]:
            x = build([doc] * 50, query, np.arange(50), np.zeros(50))
            for key in ("link", "control", "random_control", "shuffle", "distance", "idf"):
                np.testing.assert_array_equal(x[key], 0.)
