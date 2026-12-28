"""Synthetic checks only. No corpus, encoder, or external scorer is used."""

import itertools
import json
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from experiments.fragment_index import credit


def _brute(dialogue, cuts):
    """Re-sort every single and double substitution, including equal scores."""
    y = dialogue["Y"]
    options = [range(len(x)) for x in dialogue["X"]]
    actions = [(i, k) for i, ks in enumerate(options) for k in ks]

    def counts(*edits):
        choices = list(cuts)
        for i, k in edits:
            choices[i] = k
        result = []
        for q, labels in enumerate(y):
            scores = [s[q, k] for s, k in zip(dialogue["S"], choices)]
            ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            result.append(sum(int(labels[i]) for i in ranked[:5]))
        return np.asarray(result)

    original = counts()
    singles = np.column_stack([counts(a) for a in actions])
    gold = y.sum(axis=1)
    hits = original == gold
    gain = (singles == gold[:, None]).astype(int) - hits[:, None]
    ceiling = (singles == gold[:, None]).any(axis=1)
    for a, b in itertools.combinations(actions, 2):
        if a[0] != b[0] and a[1] != cuts[a[0]] and b[1] != cuts[b[0]]:
            ceiling |= counts(a, b) == gold
    return singles - original[:, None], gain, ceiling


def _boundary_dialogue(questions=2):
    # Session 4 wins a tie with 5. Changing either one repairs q0 and harms q1.
    x = [np.zeros((1, 6)) for _ in range(4)]
    x += [np.vstack([np.zeros(6), np.eye(6)[i]]) for i in (0, 1)]
    scores = [np.full((questions, 1), 10) for _ in range(4)]
    scores.extend([np.array([[4, 6], [5, 4]])[:questions],
                   np.array([[5, 4], [5, 6]])[:questions]])
    y = np.zeros((questions, 6), dtype=bool)
    y[:, 4] = True
    return {"X": x, "S": scores, "Y": y}


@unittest.skipIf(np is None, "NumPy is optional for the fragment index experiment")
class TestFragmentCredit(unittest.TestCase):
    def test_features_and_tie_breaks(self):
        a, b = np.eye(2, 384, dtype=np.float32)
        x = credit.features(["A a!", "a B", "b", "b"], np.stack([a, a, b, b]))
        self.assertEqual(x.shape, (3, 6))
        np.testing.assert_allclose(x[1], [1, .5, 1, .5, .5, 1])
        np.testing.assert_allclose(x[:, 5], [.5, 1, .5])
        self.assertTrue(np.isfinite(credit.features(["!", "?", "."], [a, -a, a])).all())
        self.assertEqual(credit.features(["single"], a[None]).shape, (1, 6))
        self.assertEqual(credit.select({"w3": [0] * 6}, x), {"w3": 1})
        self.assertEqual(credit.select({"w3": [-1, 0, 0, 0, 0, 0]}, x), {"w3": 0})
        self.assertEqual(credit.select({"w3_fixed": [1, 2]}, np.ones((4, 6))),
                         {"w3_fixed": 1})
        with self.assertRaises(ValueError):
            credit.features([], np.empty((0, 384)))

    def test_all_feedback_and_double_ceiling_against_brute_force(self):
        rng = np.random.default_rng(127)
        for n in (3, 5, 6, 7, 9):
            widths = [1 + (i % 4) for i in range(n)]
            y = rng.random((31, n)) < .35
            y[np.arange(len(y)), rng.integers(n, size=len(y))] = True
            y[0] = True  # More than five evidence sessions is infeasible.
            raw = {
                "X": [rng.random((w, 6)) for w in widths],
                "S": [rng.integers(-2, 3, (len(y), w)) for w in widths],
                "Y": y,
            }
            d = credit._Dialogue(raw)
            cuts = tuple(int(rng.integers(w)) for w in widths)
            count, gain, ceiling = _brute(raw, cuts)
            feedback = d.feedback(cuts)
            np.testing.assert_array_equal(feedback.count, count)
            np.testing.assert_array_equal(feedback.credit, gain)
            np.testing.assert_array_equal(d.double_ceiling(feedback.base), ceiling)

    def test_zero_single_credit_can_hide_three_types_of_joint_repair(self):
        # Two promotions, a promotion and a demotion, then two demotions.
        scores = [np.full((3, 1), 10) for _ in range(3)]
        scores.extend([np.array(rows) for rows in (
            [[5, 5], [5, 1], [5, 1]], [[4, 4], [4, 4], [4, 1]],
            [[3, 7], [7, 7], [7, 7]], [[2, 7], [2, 4.5], [2, 2]],
        )])
        y = np.zeros((3, 7), dtype=bool)
        y[:, -2:] = True
        raw = {"X": [np.zeros((s.shape[1], 6)) for s in scores], "S": scores, "Y": y}
        _, diagnostics = credit.fit([raw])
        for report in diagnostics["rounds"]:
            total = report["total"]
            self.assertEqual(total["positive"], 0)
            self.assertEqual(total["single_ceiling"], 0)
            self.assertEqual(total["double_ceiling"], 3)
            self.assertEqual(total["double_only_fixes"], 3)
            self.assertEqual(total["policy_hits"], 0)

    def test_net_credit_and_positive_only_control(self):
        raw = _boundary_dialogue()
        models, diagnostics = credit.fit([raw])
        first = diagnostics["rounds"][0]["total"]
        for sign in ("positive", "negative"):
            self.assertEqual(first[sign], 2)
            self.assertEqual(first[sign + "_evidence"], 1)
            self.assertEqual(first[sign + "_distractor"], 1)
        self.assertEqual(first["single_fixes"], 1)
        self.assertEqual(first["single_losses"], 1)
        self.assertEqual(first["single_ceiling"], 2)
        self.assertEqual(models["w3"], [0] * 6)
        self.assertEqual(models["w3_fixed"], [1, 2])
        # Signed targets cancel in round one. The positive-only policy moves
        # both sessions, so no single move can then repair the second question.
        d = credit._Dialogue(raw)
        feedback = d.feedback((0,) * 6)
        np.testing.assert_array_equal(d.target("w3_positive", feedback, None)[-4:],
                                      [-.5, .5, -.5, .5])
        self.assertEqual(models["w3_positive"], [0] * 6)

    def test_recompute_on_deployed_policy_and_serialization(self):
        # After both repairs deploy, reverting either alone no longer hurts.
        # Round two then has zero credit and falls back to half.
        raw = _boundary_dialogue(1)
        result = credit.fit([raw, raw])
        self.assertEqual(result, credit.fit([raw, raw]))
        models, diagnostics = json.loads(json.dumps(result, allow_nan=False))
        first, second = diagnostics["rounds"]
        self.assertEqual(len(first["by_dialogue"]), 2)
        self.assertEqual(first["total"]["policy_fixes"], 2)
        self.assertEqual(second["total"]["base_hits"], 2)
        self.assertEqual(second["total"]["policy_losses"], 2)
        self.assertEqual(second["total"]["change_rate"], 2 / 6)
        choices = credit.select(models, raw["X"][4])
        self.assertEqual(set(choices), {"w3", "w3_once", "w3_fixed", "w3_positive",
                                        "w3_shuffle", "w3_count", "w3_relevance"})
        self.assertEqual(choices["w3_once"], 1)
        self.assertEqual(choices["w3"], 0)
        self.assertEqual(choices["w3_fixed"], 1)
        packed = credit.pack(models)
        self.assertEqual(set(packed), set(choices))
        for name, payload in packed.items():
            self.assertEqual(len(payload), 16 if name == "w3_fixed" else 48)
            np.testing.assert_array_equal(np.frombuffer(payload, dtype="<f8"), models[name])
        with self.assertRaises(ValueError):
            credit.pack({"w3": [0] * 65})


if __name__ == "__main__":
    unittest.main()
