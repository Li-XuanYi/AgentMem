"""Post hoc full-history optimum for the uniform MineSweeperEasy population.

The 14-step horizon requires 14 distinct safe clicks. At the first repeat or
abandonment, every compatible board would lose. Committing to the safe cells
of any one compatible board instead wins at least that board. Thus maximizing
wins rules out both choices, regardless of the smaller penalty for a repeat.

Among fresh clicks we may take any jointly safe cell first. Simulate the old
strategy, supplying its stored clue when that cell would have been opened.
Every win still takes 14 clicks. A loss that omitted the cell gains a safe
click before the mine, or wins outright if that was the last safe cell.
"""
from functools import cache

from experiments.obligations.game import ALL, SAFE


_CELLS = (1 << 16) - 1
_CLUES = tuple(
    tuple(sum(1 << i for i, row in enumerate(SAFE) if row.get(a) == clue)
          for clue in range(3))
    for a in range(16)
)
_MINES = tuple(ALL ^ sum(groups) for groups in _CLUES)


def baseline():
    """Return game.baseline's (policy, paths), maximizing wins then total return."""
    @cache
    def solve(worlds, remaining):
        # Each surviving board still has both mines among the unopened cells.
        if remaining.bit_count() == 2:
            return worlds.bit_count(), 0, None

        actions = [a for a in range(16) if remaining & (1 << a)]
        for a in actions:
            if not worlds & _MINES[a]:
                actions = (a,)
                break

        # Every loss has exactly one mine. At equal wins its contribution is
        # fixed, so counting safe clicks compares returns with integer arithmetic.
        best = (-1, -1)
        for a in actions:
            wins = steps = 0
            for mask in _CLUES[a]:
                child = worlds & mask
                if child:
                    w, s, _ = solve(child, remaining ^ (1 << a))
                    wins += w
                    steps += child.bit_count() + s
            if (wins, steps) > best:
                best, chosen = (wins, steps), a  # first in row-major order on ties
        return *best, chosen

    policy, paths = {}, []
    for row in SAFE:
        worlds, remaining = ALL, _CELLS
        moves, history = (), ()
        while len(moves) < 14:
            _, _, a = solve(worlds, remaining)
            policy[history] = a
            moves += (a,)
            if a not in row:
                break
            clue = row[a]
            history += (clue,)
            worlds &= _CLUES[a][clue]
            remaining ^= 1 << a
        paths.append((moves, history))
    solve.cache_clear()
    return policy, paths
