"""Check the smaller address and exact conditional sign-test bound."""
from io import BytesIO
import itertools
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("compact audit requires numpy")

from experiments.fragment_index import compact, index


class CompactTests(unittest.TestCase):
    def test_complete_rank_matches_control(self):
        rng = np.random.default_rng(2026)
        docs = [["red lion"], ["grey lion"], ["wood"], ["bird"], [""],
                ["one " * 65, "lion"], ["other"]]
        vectors = {}
        def lookup(text):
            if text not in vectors:
                vectors[text] = index.unit(rng.normal(size=index.DIM).astype(np.float32))
            return vectors[text]
        records, small = [], []
        for turns in docs:
            chunks = np.stack([lookup(c) for c in compact.data.blocks(turns)])
            records.append(index.pack(index.unit(chunks.mean(axis=0)), index.boundaries(chunks)[0],
                                      index.bloom(index.words(" ".join(turns)))))
            block = compact.record(turns, lookup)
            self.assertEqual(len(block), 768)
            self.assertEqual(block, records[-1][:384] + records[-1][-384:])
            small.append(block)
        query = lookup("red")
        packets = [(len(docs), terms, query) for terms in (["lion", "wood"], [])]
        expected = [compact.run.top5(index.lookup_scores(records, q, terms, True)["no_local"])
                    for _, terms, q in packets]
        blob = bytes(index.HEADER) + b"".join(small) * 2
        self.assertEqual(compact.replay(BytesIO(blob), packets), expected)
        for corrupt in (blob[:-1], blob+b"0", b"a"+blob[1:]):
            with self.assertRaises(ValueError):
                compact.replay(BytesIO(corrupt), packets)

    def test_floor_exhaustive_with_losses_and_ties(self):
        for changes in itertools.product(range(-2, 3), repeat=4):
            if sum(changes) <= 0:
                continue
            signs = itertools.product((-1, 1), repeat=4)
            tail = sum(abs(sum(x*y for x, y in zip(changes, s))) >= sum(changes)
                       for s in signs)
            r = sum(x > 0 for x in changes)
            self.assertGreaterEqual(tail/16, compact.p_floor(4, 4-r)["p_floor_if_positive"])
        self.assertIsNone(compact.p_floor(3, 3)["p_floor_if_positive"])
        with self.assertRaises(ValueError):
            compact.p_floor(3, 4)
        self.assertEqual(compact.p_floor(312, 308)["p_floor_if_positive"], .125)
