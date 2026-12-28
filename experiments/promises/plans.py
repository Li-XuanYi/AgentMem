"""Order-preserving visit reduction for the weak order of BabyAI GoToSeq."""
from functools import lru_cache
from itertools import combinations

MODES = ("ledger", "promise", "same", "adjacent", "unsafe")


def indices(mask):
    return tuple(i for i in range(mask.bit_length()) if (mask >> i) & 1)


def guarantees(task):
    # Unspecified color is not itself one of the physical colors.
    return tuple(task.matches(k, c) for k, c in task.targets)


def subsequences(sequence):
    for n in range(len(sequence) + 1):
        yield from combinations(sequence, n)


def covers(task, pending, masks):
    """Independent hand-coded cut test, allowing the boundary in both stages."""
    first = pending & task.groups[0]
    second = pending & (task.start ^ task.groups[0])
    if not masks:
        return not pending
    for k in range(len(masks)):
        left = right = 0
        for j, hit in enumerate(masks):
            if j <= k:
                left |= hit
            if j >= k:
                right |= hit
        if first & left == first and second & right == second:
            return True
    return False


def finish(task, pending, visits):
    masks = guarantees(task)
    for i in visits:
        pending = task.advance(pending, masks[i])
    return pending


def optimal(task, pending):
    """Shortest subsequence, ties by the leftmost retained indices."""
    masks = guarantees(task)
    seq = indices(pending)

    @lru_cache(None)
    def solve(j, state):
        if not state:
            return ()
        if j == len(seq):
            return None
        i = seq[j]
        skip = solve(j + 1, state)
        use = solve(j + 1, task.advance(state, masks[i]))
        candidates = [] if skip is None else [skip]
        if use is not None:
            candidates.append((i,) + use)
        return min(candidates, key=lambda x: (len(x), x), default=None)

    plan = solve(0, pending)
    solve.cache_clear()
    return plan


def select(task, pending, mode):
    seq = indices(pending)
    if mode == "ledger":
        return seq
    if mode == "promise":
        return optimal(task, pending)
    masks = guarantees(task)
    if mode == "unsafe":
        return tuple(i for i in seq if not any(j > i and masks[j] & (1 << i) for j in seq))
    if mode == "same":
        def sufficient(s):
            for group in task.groups:
                seen = 0
                for i in s:
                    if group & (1 << i):
                        seen |= masks[i]
                if pending & group & ~seen:
                    return False
            return True
    elif mode == "adjacent":
        # A deletion must be covered by its immediate successor in the
        # pre-deletion queue. Chains of such entailments are allowed.
        def sufficient(s):
            return all(i in s or (k+1 < len(seq) and masks[seq[k+1]] & (1 << i))
                       for k, i in enumerate(seq))
    else:
        raise ValueError(mode)
    return next(s for s in subsequences(seq) if sufficient(s))
