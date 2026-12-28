"""Synthetic boundary checks for the disk image and deployable training scores."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("index study requires numpy")

from experiments.fragment_index import banks, credit, data, index, run


class IndexBoundaries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(37)
        self.table = {}
        self.models = {m: [0.] * 6 for m in banks.METHODS if m.startswith("w3")}
        self.models["w3_fixed"] = [1., 2.]

    def lookup(self, text):
        if text not in self.table:
            self.table[text] = index.unit(self.rng.normal(size=384).astype(np.float32))
        return self.table[text]

    def test_pack_round_trip(self):
        payloads = credit.pack(self.models)
        for name in banks.METHODS:
            blob = banks.header(name, payloads)
            self.assertEqual(len(blob), 512)
            self.assertEqual(banks.restore(name, blob), self.models.get(name, []))
        with self.assertRaises(ValueError):
            banks.restore("w3", bytes(511))
        with self.assertRaises(ValueError):
            banks.header("w3", {})
        with self.assertRaises(ValueError):
            banks.restore("half", bytes(511) + b"x")

    def test_packing_and_content(self):
        block = lambda n: " ".join(map(str, range(n)))
        self.assertEqual([len(b.split()) for b in data.blocks([block(50), block(15), block(130)])],
                         [50, 15, 64, 64, 2])
        self.assertEqual(data.blocks([]), [""])
        self.assertEqual(data.views("a b c"), ("a b c", "a c", "b"))
        a = {"haystack_sessions": [[dict(role="user", content="test", has_answer=True),
                                     dict(role="assistant", content="not available")]]}
        self.assertEqual(data.target_inputs(a), [["test"]])
        a["haystack_sessions"][0][0].pop("has_answer")
        self.assertEqual(data.target_inputs(a), [["test"]])
        self.assertEqual(index.words("X-52 x"), {"x", "52"})

    def test_bloom_no_false_negatives(self):
        terms = [f"token{i}" for i in range(700)]
        hit = index.presence(np.stack([index.bloom(terms), index.bloom([])]), terms)
        self.assertTrue(hit[0].all())
        self.assertFalse(hit[1].any())
        np.testing.assert_allclose(index.lexical(hit), [1., 0.], atol=1e-13, rtol=0)
        for blank in [np.ones((2, 1)), np.empty((2, 0))]:
            np.testing.assert_array_equal(index.lexical(blank), [0., 0.])

    def test_small_sessions_cannot_claim_new_coverage(self):
        for docs in ([], ["a single chunk"], ["ab " * 78]):
            packed = index.encode_document(docs, self.lookup, self.models)
            self.assertEqual(set(packed), set(banks.METHODS))
            self.assertTrue(all(len(b) == 1536 for b in packed.values()))
            for k, b in packed.items():
                if k.startswith(("w1", "w3")):
                    self.assertEqual(b, packed["half"])

    def test_training_matches_packed_deployment_for_every_cut(self):
        # Regression for a normalization that changed one int8 coordinate.
        x = index.unit(self.rng.normal(size=(2206, 3, 384)).astype(np.float32))[-1]
        q = np.eye(1, 384, k=220, dtype=np.float32)[0]
        d = -q.copy()
        d[:20] = 127
        docs = [["u"]] * 4 + [[(a + " ") * 64 for a in "abc"], ["z"]]
        self.table.update(dict(u=q, z=index.unit(d), **{"?": q}))
        self.table.update(zip(data.blocks(docs[4]), x))
        qa = [("?", [4]), ("b", [4]), ("u z?", [0])]
        dataset = index.training_inputs(docs, qa, self.lookup)
        base = [index.encode_document(doc, self.lookup, self.models)["half"] for doc in docs]
        for cut, pair in enumerate(index.boundaries(x)):
            base[4] = index.pack(index.unit(x.mean(axis=0)), pair, index.bloom({"a","b","c"}))
            for j, (question, _) in enumerate(qa):
                deployed = index.lookup_scores(base, self.lookup(question),
                                               sorted(index.words(question)))["mixed"]
                training = [row[j, cut if i == 4 else 0] for i, row in enumerate(dataset["S"])]
                np.testing.assert_array_equal(deployed, training)
                if j == 0:
                    self.assertEqual(4 in run.top5(deployed), bool(cut))

    def test_disk_read_two_tasks_without_cache(self):
        history = [[[str(i)] for i in range(7)], [["item " * i] for i in range(5, 450, 56)]]
        question = self.lookup("one item")
        terms = ["one", "item"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = banks.build(root, history, self.models, self.lookup)
            self.assertEqual(summary["sessions"], 15)
            refs = [index.encode_document(doc, self.lookup, self.models) for doc in history[1]]
            self.table.clear()
            scores = banks.retrieve(root, 7, 8, question, terms, Counter())
            for method in banks.METHODS:
                rec = [ref[method] for ref in refs]
                np.testing.assert_array_equal(scores[method],
                    index.lookup_scores(rec, question, terms)["mixed"])
                self.assertEqual((root/(method+".bin")).stat().st_size, 512+15*1536)
            with self.assertRaises(ValueError):
                banks.read_records(root/"w3.bin", 14, 2)

    def test_no_answer_or_invalid_references(self):
        row = {"conversation": {"session_1":[{"text":"foo", "dia_id":"D1:1"}]},
               "qa":[dict(question="foo", category=2, evidence=refs)
                     for refs in [["D1:1"], ["D1:1","X:2"], []]]}
        output, counts = data.training([row])
        self.assertEqual(output[0][1], [("foo",[0])])
        self.assertEqual(counts, dict(eligible=1, unmapped=1, empty=1, sessions=1))


if __name__ == "__main__":
    unittest.main()
