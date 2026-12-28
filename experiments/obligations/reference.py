"""Exact conditional planning and message counts for small handoff instances."""

from functools import cache


def feasible(rows: tuple[dict[int, int], ...]) -> bool:
    """Can a single worker finish every row using only its own replies?"""
    actions = tuple(frozenset(row) for row in rows)

    @cache
    def solve(worlds: tuple[int, ...], done: frozenset[int]) -> bool:
        if len(worlds) < 2:
            return True
        first = actions[worlds[0]]
        if all(actions[i] == first for i in worlds[1:]):
            return True  # Execute the same remaining actions in every world.

        # Every action taken so far is common to all surviving worlds.
        safe = first.difference(done)
        for i in worlds[1:]:
            safe = safe.intersection(actions[i])

        # OR over all safe actions, even those with only one possible reply.
        for action in safe:
            branches: dict[int, list[int]] = {}
            for i in worlds:
                branches.setdefault(rows[i][action], []).append(i)
            after = done | {action}
            if all(solve(tuple(group), after) for group in branches.values()):
                return True
        return False

    return solve(tuple(range(len(rows))), frozenset())


def minimum(histories: tuple[tuple[dict[int, int], ...], ...]) -> int | None:
    """Minimize messages over partitions of whole histories, or return None."""
    @cache
    def can_share(mask: int) -> bool:
        return feasible(tuple(
            row for i, history in enumerate(histories) if mask & (1 << i)
            for row in history
        ))

    @cache
    def cost(mask: int) -> int | None:
        if not mask:
            return 0
        if can_share(mask):
            return 1

        # The first group contains the lowest set bit. Enumerate every
        # nonempty remainder, avoiding permutations of the same partition.
        others = mask & (mask - 1)
        rest = others
        best = None
        while rest:
            if can_share(mask ^ rest):
                tail = cost(rest)
                if tail is not None and (best is None or 1 + tail < best):
                    best = 1 + tail
                    if best == 2:
                        break  # One message was already ruled out.
            rest = (rest - 1) & others
        return best

    return cost((1 << len(histories)) - 1)
