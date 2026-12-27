from unittest import TestCase

from experiments.oracle.pairs import compare, contrasts


def sample(trial, reward, args, reply="ok"):
    return dict(task_id=7, trial=trial, reward=reward, traj=[
        dict(role="user", content="Please check."),
        dict(role="assistant", tool_calls=[dict(function=dict(name="lookup", arguments=args))]),
        dict(role="tool", name="lookup", content=reply),
    ])


class PairTests(TestCase):
    def test_pair_all_even_trials_with_same_signature_and_opposite_reward(self):
        rows = [sample(0, 0, {}), sample(1, 1, {}), sample(2, 0, {}),
                sample(4, 1, {}, "other"), sample(6, 1, {}, "Error: rejected")]
        found = [(a["trial"], b["trial"]) for a, b in contrasts(rows[::-1])]
        self.assertEqual(found, [(0, 4), (2, 4)])

    def test_user_offsets_are_independent_of_tool_ordinals(self):
        a = sample(0, 1, '{"color":"red"}')
        b = sample(2, 0, {"color": "red"})
        b["traj"].insert(1, dict(role="user", content="One more detail."))
        diff = compare(a, b)
        self.assertEqual(diff["user"], [None, 1])
        self.assertIsNone(diff["args"])
        self.assertIsNone(diff["reply"])
        b["traj"][2]["tool_calls"][0]["function"]["arguments"]["color"] = "blue"
        self.assertEqual(compare(a, b)["args"], [1, 2])
        self.assertIsNone(compare(a, b)["reply"])
