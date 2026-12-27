"""Which receipts must we open to reproduce every new word assignment?"""

from functools import lru_cache
from itertools import combinations, product
import json

from .learner import Cell, bits, certificate, separation_plan


def live(cells):
    return tuple(sorted({s for s in cells if s.possible and s.pending}))


def pending(cells):
    mask = 0
    for s in cells:
        mask |= s.pending
    return mask


def depth(cells, actions):
    """Exact adaptive minimax cost on small pools. Return depth and first slot."""
    @lru_cache(None)
    def dp(state):
        if not state:
            return 0, None
        return min((1+max(dp(live(s.settle(i, actions[i], y) for s in state))[0]
                          for y in (0, 1)), i) for i in bits(pending(state)))

    return dp(live(cells))


def capacity(k, d):
    levels = min(d, k)
    return levels*d-levels*(levels-1)//2


def construct(k, d):
    """The action and the set of words assigned to each new slot are generated."""
    if k < 2 or d < 1:
        raise ValueError("need two actions and a positive depth")
    groups = min(k, d)
    actions = list(range(groups-1))
    cells = []
    for i in range(groups):
        gates = min(i+1, groups-1)
        jobs = (1 << gates)-1
        for _ in range(d-gates):
            jobs |= 1 << len(actions)
            actions.append(i)
        cells.append(Cell(1 << i, jobs))
    return tuple(cells), tuple(actions)


def code_capacity(rows, depth_limit):
    """An entry of each binary row gives the feedback predicted for that action."""
    @lru_cache(None)
    def solve(labels, d):
        if not labels or not d:
            return 0
        return 1 + max(sum(solve(tuple(l for l in labels if rows[l][a] == b), d-1)
                           for b in (0, 1)) for a in range(len(rows[0])))

    return solve(tuple(range(len(rows))), depth_limit)


def complete(state, actions, outcomes):
    for i, y in enumerate(outcomes):
        state = state.settle(i, actions[i], y)
    return state.possible


def choose_test(cells, actions):
    """Generate a cheap separating receipt test; prioritize its most shared slot."""
    live_cells = live(cells)
    if not live_cells:
        return None
    if len(live_cells) > 1:
        plans = [(separation_plan(a, b)[:3], a, b) for a, b in combinations(live_cells, 2)]
        target = min(plans)[0]
        test = min(certificate(a, b, actions) for key, a, b in plans if key == target)
        queries = [i for i, _ in test[3]]
    else:
        queries = list(bits(live_cells[0].pending))
    return min(queries, key=lambda i: (-sum(c.pending >> i & 1 for c in live_cells), i))


def execute(pool, truths, strategy):
    """Caller pays for a receipt only when it is inspected, and cannot see others."""
    opened = []
    while pending(pool.groups):
        if strategy == "contrast":
            i = choose_test(pool.groups, pool.actions)
        else:
            live_jobs = list(bits(pending(pool.groups)))
            i = (min if strategy == "forward" else max)(live_jobs)
        opened.append(i)
        pool.receive(i, truths[i])
    return opened


def exact_check():
    # Compare the constructive bound against an exact minimax solver.
    small = []
    for k in (2, 3, 4):
        for d in range(1, 5):
            cells, actions = construct(k, d)
            optimum = depth(cells, actions)[0]
            if optimum != d or len(actions) != capacity(k, d):
                raise AssertionError("wrong bound")
            small.append([k, d, len(actions), optimum])
    # Exhaust every collection of active cells for 2 actions and 2 pending jobs.
    universe = [Cell(s, p) for s in range(1, 4) for p in range(1, 4)]
    count = 0
    for acts in product(range(2), repeat=2):
        for mask in range(1 << len(universe)):
            cells = [universe[j] for j in bits(mask)]
            if pending(cells).bit_count() > capacity(2, depth(cells, acts)[0]):
                raise AssertionError("small counterexample")
            count += 1
    return dict(constructions=small, exhaustive=count,
                scaling=[[k, d, capacity(k, d)] for k, d in ((9, 64), (9, 512), (64, 64))])


if __name__ == "__main__":
    print(json.dumps(exact_check(), indent=2))
