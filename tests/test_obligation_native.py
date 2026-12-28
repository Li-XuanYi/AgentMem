import unittest
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from unittest.mock import patch

from experiments.obligations.native import corpus, verify


class NativeReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if version("popgym") != "1.0.7":
                raise unittest.SkipTest("requires POPGym 1.0.7")
        except PackageNotFoundError:
            raise unittest.SkipTest("optional POPGym unavailable")
        cls.seeds = corpus()

    def setUp(self):
        # Synthetic terminal traces only. The first layout has mines at 0 and 1.
        self.episodes = [((i,), -4 / 7, False) for i, _ in combinations(range(16), 2)]

    def test_first_native_seed_per_layout(self):
        from popgym.envs.minesweeper import MineSweeperEasy

        env = MineSweeperEasy()
        self.addCleanup(env.close)
        seeds = {}
        for seed in range(max(self.seeds) + 1):
            env.reset(seed=seed)
            layout = tuple(env.get_state().nonzero()[0])
            seeds.setdefault(layout, seed)
        self.assertEqual(self.seeds, tuple(seeds[p] for p in combinations(range(16), 2)))

    def test_success_timeout_and_last_step_mine(self):
        self.episodes[0] = (tuple(range(2, 16)), 1.0, True)
        self.episodes[1] = ((1,) * 14, 1 / 14 - 13 / 24, False)
        self.episodes[2] = ((1,) * 13 + (3,), -1.0, False)
        self.assertEqual(verify(self.seeds, self.episodes), 117 + 3 * 14)

    def test_cached_trace_still_checks_all_reports_and_seeds(self):
        self.assertEqual(verify(self.seeds, self.episodes), 120)
        with self.assertRaises(ValueError):
            verify(self.seeds[::-1], self.episodes)
        with self.assertRaises(ValueError):
            verify(tuple(map(float, self.seeds)), self.episodes)
        for reward, success in ((0, False), (-4 / 7, True)):
            self.episodes[-1] = ((14,), reward, success)
            with self.subTest(reward=reward, success=success), self.assertRaises(ValueError):
                verify(self.seeds, self.episodes)

    def test_rejects_missing_invalid_and_incomplete_traces(self):
        with self.assertRaises(ValueError):
            verify(self.seeds, self.episodes[:-1])
        for actions in ((), (-1,), (16,), (0.0,), (2,), (0, 1), (2,) * 15):
            self.episodes[0] = (actions, 1 / 14 if actions == (2,) else -4 / 7, False)
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                verify(self.seeds, self.episodes)

    def test_checks_observation_reward_and_both_flags(self):
        from popgym.envs.minesweeper import MineSweeperEasy

        self.episodes[0] = ((1,), -4 / 7, False)
        for field, wrong in enumerate((1, 0.0, False, True)):
            result = [2, -4 / 7, True, False, {}]
            result[field] = wrong
            with self.subTest(field=field), patch.object(
                MineSweeperEasy, "step", return_value=result
            ):
                with self.assertRaisesRegex(RuntimeError, "step 1"):
                    verify(self.seeds, self.episodes)
