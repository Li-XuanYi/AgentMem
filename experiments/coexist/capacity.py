"""Post-study checks for extra live states and a deployment storage tradeoff."""

from math import ceil
from statistics import mean

from .compiler import Contract, solve
from .study import evaluate, sample, sign, training_episode
from .world import ANCHORS, REST, block_edges, tiny


def nine_columns():
    # Same local assignment for every head and port. Column 8 is extra.
    local = {**dict(zip(ANCHORS, ((0, 1), (2, 3), (4, 5), (6, 7)))),
             **dict(zip(REST, ((0, 8), (0, 1), (3, 8), (4, 5), (2, 1), (4, 5))))}
    # The last five pairs cover singleton bans, copy edges, both path signs,
    # and the formerly missing comparison. Copies all use the same labels.
    for i, j in block_edges() + [(1, 8), (3, 5), (2, 7), (6, 7), (0, 3)]:
        assert set(local[i]).isdisjoint(local[j])
    for row in local.values():
        for c in set(row) & {0, 1}:
            assert row.index(c) == c
    return local


class ReferenceFlag:
    """Use four ordinary colors and a reserved fifth color for the reference."""

    def __init__(self, colors, reference):
        self.write = tuple(tuple(4*(4 if x == reference else c)+y for y in range(4))
                           for x, (c,) in enumerate(colors))
        self.advance = tuple(m ^ 1 for m in range(20))

    def read(self, pair, m):
        first, second = (m in self.write[x] for x in pair)
        if not first and not second:
            raise ValueError("unreachable")
        return int(first)-int(second), m % 4


def control(seeds=120, jobs=384):
    g = tiny()
    colors = solve(Contract(g.n, g.old, ()), 1)
    blank = ReferenceFlag(colors, None)
    rewards = []
    for seed in range(seeds):
        theta, stream = sample(seed, jobs)
        # First request names the reference. No input from the future.
        pair, *_ = training_episode(g, blank, theta, stream[0])
        p = ReferenceFlag(colors, pair[0])
        signed = {}
        for draw in stream[1:]:
            q, _, e, a, reward = training_episode(g, p, theta, draw)
            signed[q] = signed.get(q, 0) + e*a*(2*reward-1)
        seen = tuple(signed)
        rewards.append(evaluate(g, theta, seen, p, lambda i, e: e*sign(signed[seen[i]])))
    return mean(rewards)


def bytes_for(n, *, fixed_width=False):
    """A specified serialization, not a minimum. One deployed model per batch."""
    # For both: number of records and comparisons, reference, three partners
    # (1 byte each), three sign bits padded to a byte. The old graph can be
    # dropped for execution. Read rules and updates follow from the codebook.
    header = 7
    growth = 5*n if fixed_width else (20**n-1).bit_length()
    return (header+ceil((132+4*n)/8), header+ceil((44+growth)/8))


if __name__ == "__main__":
    print(nine_columns())
    print("20-state mean", control())
    for n in (1, 32, 88, 128, 256, 274, 512, 1024):
        print(n, bytes_for(n), bytes_for(n, fixed_width=True))
