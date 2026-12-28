"""Deferral code boundaries, public observations and action costs."""
from itertools import product
from math import perm, comb
import unittest

from experiments.commitment import flex as f
from experiments.commitment.policy import DOWN, rank, volume


def prefix(width, mode, values, expected, permanent=()):
    """Feed a specified public transcript, discarding all controller scratch."""
    mask = dict(enumerate(permanent, start=52-len(permanent)))
    state = bytes(width)
    labels = []
    for t, pos in enumerate(expected[:-1]):
        assert pos not in mask
        exposed = {pos:values[pos]}
        if t % 2:
            prev = expected[t-1]
            assert prev != pos
            exposed[prev] = values[prev]
            reward = 1/26 if values[prev] == values[pos] else -1/52
            if reward > 0:
                mask.update(exposed)
        else:
            reward = 0
        board = tuple(exposed.get(i, mask.get(i, DOWN)) for i in range(52))
        action, state, tag = f.act(mode, width, bytes(bytearray(state)), board, reward)
        assert action == expected[t+1], (t, pos, action, expected[t+1], tag)
        assert len(state) == width
        labels.append(tag)
    return labels


class TestDeferral(unittest.TestCase):
    def test_total_capacity_for_every_alphabet(self):
        for width, m in zip((3, 4, 5), (4, 6, 8)):
            self.assertEqual(f.limit(width), m)
            for d in range(1, 14):
                cap = f.space(width, d, m)
                self.assertLessEqual(cap.total*52, 256**width)
                self.assertEqual(cap.duplicates, sum(comb(n, 2)*perm(d, n-1)
                                                    for n in range(2, m+1)))
                self.assertEqual(cap.exits, (m-2)*perm(d, m-1)+(m-1)*perm(d, m))
                self.assertEqual(cap.singles, volume(d, cap.length))
            self.assertGreater(max(f.space(width, d, m+1).total*52 for d in range(1, 14)),
                               256**width)

    def test_small_alphabet_full_codebook(self):
        a = (1, 3, 4, 7, 10)
        table = f.space(3, 5, 4)
        coded = set()
        for n in range(6):
            for word in product(a, repeat=n):
                if len(set(word)) != n and not (n <= 4 and len(set(word)) == n-1):
                    continue
                jumps = [0]
                if len(set(word)) == n and n in (3, 4):
                    jumps.extend(range(2, n+1))
                for jump in jumps:
                    code = f.encode(word, a, 4, table, jump)
                    self.assertEqual(f.decode(code, a, 4, table), (word, jump))
                    coded.add(code)
        self.assertEqual(coded, set(range(table.total)))

    def test_forced_exit_retires_a_rank(self):
        # AA BA CA DE. Reclaim A at 3 and 5 while cursor 7 stays hidden.
        events = prefix(3, "always", (0,0,1,0,2,0,3,4,1),
                        [0,1,2,3,4,5,6,7,3,5,8,2])
        self.assertIn("exit", events)
        self.assertIn("cash_old", events)
        self.assertEqual(events[-1], "known")
        # The selective rule sees two A's already collected and pays now.
        self.assertNotIn("deferred", prefix(3, "defer", (0,0,1,0,2,0), [0,1,2,3,4,5,3,5,6]))

    def test_only_a_known_pair_left(self):
        pad = (0,0,1,1,2,2)+tuple(i for i in range(3, 13) for _ in range(4))
        # BA CA followed by the remaining B and C, then the known pair.
        events = prefix(3, "always", (1,0,2,0,1,2), [0,1,2,3,4,0,5,2,1,3], pad)
        self.assertEqual(events[-2:], ["finish_pair", "cash"])

    def test_still_useful_duplicate_and_triple(self):
        # BA CA DA. Remove first and third A, keep the middle copy.
        events = prefix(4, "defer", (1,0,2,0,3,0,0), [0,1,2,3,4,5,1,5,6,3])
        self.assertEqual(events.count("deferred"), 1)
        self.assertEqual(events[-1], "known")

    def test_longest_exit_address(self):
        # AB CA, then remove B,C via new matches. The two A positions
        # are now adjacent among the hidden positions. Append D,E and
        # optionally collect E first to exercise both r=n exits.
        prefix(3, "defer", (0,1,2,0,1,2,3,4,5,6),
               [0,1,2,3,4,1,5,2,6,7,8,9,0,3,10])
        prefix(3, "defer", (0,1,2,0,1,2,3,4,4,5,6),
               [0,1,2,3,4,1,5,2,6,7,8,7,9,10,0,3,11])

    def test_first_opportunity_is_local(self):
        obs = (13,13,2,0)+(13,)*48
        word = (1,0)
        before = (rank(word, tuple(range(13)))*52+3).to_bytes(3, "little")
        self.assertEqual(f.act("defer", 3, before, obs, -1/52)[0::2], (4, "deferred"))
        self.assertEqual(f.act("defer", 3, before, obs, -1/52, intervene=True)[0::2], (1, "forced_once"))

    def test_official_extra(self):
        try:
            from popgym.envs.concentration import ConcentrationHard
        except ImportError:
            self.skipTest("POPGym optional")
        from experiments.commitment.flex_run import rollout
        env = ConcentrationHard()
        try:
            for width, mode in product((3, 4, 5), f.MODES):
                row, actions = rollout(env, 811110, mode, width)
                self.assertEqual(row["flips"], len(actions))
                self.assertLessEqual(row["flips"], 104)
        finally:
            env.close()
