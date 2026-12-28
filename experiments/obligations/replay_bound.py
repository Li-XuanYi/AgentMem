"""Independently certify the midpoint eight-message exact replay comparison."""
from functools import cache
import json
from pathlib import Path

from . import expert, game
from .core import Oracle, indices
from .deploy import emit, rollout
from .replay import K, relax


def partition_bound(rows, scripts, blocks):
    """Enumerate the partitions for the only first-action budget we need to tighten."""
    @cache
    def weight(mask):
        return relax(rows, scripts, mask)[1] if mask else 0

    def visit(i, groups):
        if i == len(blocks):
            return sum(weight(g) for g in groups)
        branches = [groups[:j] + (g | blocks[i],) + groups[j+1:]
                    for j, g in enumerate(groups)]
        if len(groups) < 3:
            branches.append(groups + (blocks[i],))
        return max(visit(i+1, branch) for branch in branches)

    assert len(blocks) == 11
    return visit(0, ())


def check(planner, record, tighten):
    policy, paths = planner()
    rows, scripts, worlds, names, blocks = game.cut(paths, 7)
    oracle = Oracle(rows, scripts)
    masks = [int(m, 16) for m in record["masks"]]
    mapping = record["mapping"]
    assert len(masks) <= K == record["k"]
    assert all(0 <= j < len(masks) for j in mapping)
    assert all(b & g == 0 for i, b in enumerate(blocks)
               for j, g in enumerate(masks) if j != mapping[i])
    program = emit(policy, 7, dict(zip(names, mapping, strict=True)),
                   [oracle.tree(g, "fixed") for g in masks])
    episodes = [rollout(program, s) for s in game.SAFE]
    actual = sum(paths[i][0] == episodes[i][0] for i in worlds)
    assert actual == record["identical"] == sum(g.bit_count() for g in masks)
    assert sum(x[2] for x in episodes) == record["success"]
    upper = [0] * (K+1)
    for a in range(16):
        part = [b for b in blocks if scripts[next(indices(b))][0] == a]
        if not part:
            continue
        assert all(scripts[i][0] == a for i in indices(sum(part)))
        score = relax(rows, scripts, sum(part))
        if tighten and a == 7:
            assert score[3] == 27
            score[3] = partition_bound(rows, scripts, part)
            assert score[3] == 26
        upper = [max(upper[k-j]+score[j] for j in range(k+1)) for k in range(K+1)]
    assert actual == upper[K]
    return actual


def audit():
    data = json.loads((Path(__file__).parent / "results/replay.json").read_text("utf8"))
    return (check(game.baseline, data["registered"]["records"][-1], False),
            check(expert.baseline, data["optimum"]["records"][-1], True))


if __name__ == "__main__":
    print("Verified exact replay at eight messages:", audit())
