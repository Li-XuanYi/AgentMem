"""Small invariants, independent of downloaded data or retrieval models."""
import unittest

try:
    import numpy as np
    from experiments.decision_memory.retrieval import benchmark, bridge, compression, run
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy", "sklearn"}:
        raise
    raise unittest.SkipTest(f"Optional retrieval dependency {exc.name} missing") from exc


def raw_row(qid, doc, background="ambient"):
    return {"question_id": qid, "question": "topic",
            "haystack_session_ids": ["answer_a", "other", "answer_c"],
            "haystack_sessions": [
                [{"role": "user", "content": doc, "has_answer": True}],
                [{"role": "user", "content": background}],
                [{"role": "user", "content": "shared", "has_answer": False},
                 {"role": "assistant", "content": "hidden", "has_answer": True}]],
            "haystack_dates": ["2023", "2024", "2025"]}


class TestRetrieval(unittest.TestCase):
    def test_official_user_filter_and_dcg(self):
        row = benchmark.example(raw_row("id", "visible"))
        self.assertEqual(row.docs, ["visible", "ambient", "shared"])
        self.assertEqual(row.evidence, {"answer_a"})
        self.assertEqual(benchmark.metrics([1, 0, 2], row), (1, 1, 1))
        row.evidence.add("other")
        self.assertEqual(benchmark.metrics([2, 0], row), (1, 0, .5))

    def test_exclude_evidence_overlap_not_shared_background(self):
        raw = [raw_row("a", "hello"), raw_row("b", "  HELLO  "), raw_row("c_abs", "none"),
               raw_row("d", "another"), raw_row("e", "abcd"), raw_row("f", "separate")]
        dev, test, audit = benchmark.split(raw[::-1])
        self.assertEqual([e.qid for e in dev], ["f"])
        self.assertEqual([e.qid for e in test], ["b", "d", "e"])
        self.assertEqual(audit["hash_intersections_before"]["evidence_evidence"], 1)
        self.assertEqual(audit["hash_intersections_after"]["evidence_evidence"], 0)
        self.assertGreater(audit["hash_intersections_after"]["background_background"], 0)

    def test_cluster_and_sign_flips(self):
        rows = [benchmark.example(raw_row(str(i), doc)) for i, doc in enumerate(["x", "x", "y"])]
        labels = benchmark.clusters(rows)
        self.assertEqual(len(set(labels)), 2)
        result = benchmark.paired([1, 1, 1], [0, 0, 0], labels)
        self.assertEqual(result["p"], .5)
        self.assertEqual(result["ci95"], [1, 1])
        self.assertEqual(benchmark.paired([1], [1], [0])["p"], 1)

    def test_only_explicit_exclusive_attributes_penalized(self):
        docs = [["token"] * 32 + ["sunday"], ["sunday", "monday"], ["token"]]
        policy = {"weekday": 1}
        base = compression.encode(docs, {})
        keys = compression.encode(docs, policy)
        self.assertEqual(base.nbytes, keys.nbytes)
        self.assertEqual(keys.nbytes, 3 * 260)
        np.testing.assert_equal(base["length"], keys["length"])
        monday = compression.fingerprint("monday")
        sunday = compression.fingerprint("sunday")
        self.assertEqual(compression.features(base, [monday])[0, 2], 0)
        self.assertEqual(compression.features(keys, [monday])[:, 2].tolist(), [1, 0, 0])
        self.assertEqual(compression.features(keys, [monday, sunday])[:, 2].sum(), 0)
        self.assertEqual(compression.features(keys, [])[:, 2].sum(), 0)
        np.testing.assert_equal(compression.features(base, [sunday])[:, 0],
                                compression.features(keys, [sunday])[:, 0])

    def test_bridge_directions_dates_and_storage(self):
        docs = ["orchid purple", "orchid", "unrelated"]
        dates = ["2025", "2023", "2024"]
        graphs = bridge.write(docs, dates, [0, 0, 0, 1, 0])
        self.assertTrue(all(g.nbytes == 96 * len(docs) for g in graphs.values()))
        strengths = graphs["M2"]["strength"][:, 0]
        self.assertLess(strengths[0], strengths[1])
        self.assertEqual(strengths[2], 0.)
        np.testing.assert_allclose(graphs["symmetric"]["strength"][:, 0], [.5, .5, 0.])
        # Inserting a third record cannot change an existing pair's features.
        np.testing.assert_allclose(bridge.pair_features(docs, dates)[:2, :2],
                                   bridge.pair_features(docs[:2], dates[:2]))

    def test_fixed_pool_and_no_training_support(self):
        signal = np.arange(30, 0, -1)
        adj = np.zeros((30, 30))
        adj[0, 7] = .5
        adj[0, 24] = 1.
        selected = bridge.promote(bridge.pack(adj), list(range(20)), signal)
        self.assertEqual(selected, [0, 1, 2, 3, 7])
        graph = bridge.write(["orchid"] * 30, list(map(str, range(30))), None)
        orders = bridge.retrieve(graph, signal)
        self.assertEqual(orders["M2"], [0, 1, 2, 3, 4])
        for order in orders.values():
            self.assertEqual(len(set(order)), 5)
            self.assertTrue(set(order).issubset(set(range(20))))

    def test_ceilings_need_distinct_evidence_and_budget(self):
        from experiments.decision_memory.retrieval.diagnose import limits

        pool = list(range(20))
        proposal = [0, 1, 2, 3, 7]
        a = limits({0, 8}, pool, {7, 8}, proposal)
        self.assertFalse(a["ideal_accept"])
        self.assertTrue(a["reachable_fifth"])
        b = limits({7, 8}, pool, {7, 8}, proposal)
        self.assertFalse(b["any_fifth"])
        self.assertTrue(b["any_five"])
        self.assertFalse(limits(set(range(6)), pool, {5}, proposal)["any_five"])
        self.assertFalse(limits({22}, pool, {22}, proposal)["reachable_fifth"])

    def test_rrf_constant(self):
        np.testing.assert_allclose(run.fuse([1, 3, 2], [1, 3, 2]), [2/63, 2/61, 2/62])


if __name__ == "__main__":
    unittest.main()
