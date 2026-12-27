"""Two reviewer examples and an exact final stage for small residual pools."""

from functools import lru_cache
import json
from pathlib import Path

from .audit import choose_test, depth, live, pending
from .learner import Cell, bits


def lower_bounds(cells, k):
    return [pending(c for c in cells if c.possible >> a & 1).bit_count()
            for a in range(k)]


def choose(state, actions, limit):
    if pending(state).bit_count() <= limit:
        return depth(state, actions)[1]
    return choose_test(state, actions)


def worst(cells, actions, limit=0):
    @lru_cache(None)
    def solve(state):
        if not state:
            return 0
        i = choose(state, actions, limit)
        return 1+max(solve(live(c.settle(i, actions[i], y) for c in state))
                     for y in (0, 1))
    return solve(live(cells))


def examples():
    # Each word starts with one surviving label, in order 0, 1, 2.
    cases = (((0, 0, 2, 0), (3, 5, 14)), ((1, 2, 2, 2), (13, 11, 6)))
    output = []
    for actions, masks in cases:
        cells = tuple(Cell(1 << i, mask) for i, mask in enumerate(masks))
        output.append(dict(actions=actions, cells=masks, paths=lower_bounds(cells, 3),
                           greedy=worst(cells, actions), optimal=depth(cells, actions)[0],
                           exact_tail=worst(cells, actions, 4)))
    return output


def source(root, out):
    from .bench import ACTIONS, load
    from .revision import pending_pool

    voter = json.loads((out/"program.json").read_bytes())
    proposals = json.loads((out/"predictions.json").read_bytes())["real_world"]
    rows = load(root, "real_world")
    pool = pending_pool(voter, rows, {i: p["cells"] for i, p in proposals.items()})
    bounds = lower_bounds(pool.groups, len(ACTIONS))
    total = pending(pool.groups).bit_count()
    gold = {r["scenario_id"]: ACTIONS.index(r["expected_memory_operation"])
            for r in load(root, "real_world", True)}
    inspected = 0
    full = {t for c, group in pool.groups.items() for t in group
            if all((pool.actions[i] == gold[rows[i]["scenario_id"]]) == bool(y)
                   for i, y in c.requires(next(bits(c.possible)), pool.actions).items())}
    while pending(pool.groups):
        i = choose(live(pool.groups), pool.actions, 8)
        sid = rows[i]["scenario_id"]
        pool.receive(i, int(pool.actions[i] == gold[sid]))
        inspected += 1
    if set(pool.program()) != full:
        raise AssertionError("unexpected verdict")
    return dict(paths=bounds, worst_upper=total, exact_tail_8=inspected)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(dict(examples=examples(), source=source(args.data, args.out)), indent=2))
