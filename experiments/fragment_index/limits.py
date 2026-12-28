"""Post-hoc, per-question bounds for independently chosen session cuts."""

from math import isfinite
from operator import index


def limits(scores, base, gold, k=5) -> dict:
    """Return exact all-evidence top-k bounds. All indices start at zero.

    scores[i][j] is session i's score at cut j. Each changed session costs
    one edit. Equal scores favor earlier sessions. Both one-sided bounds
    include the unchanged baseline.
    """
    k = index(k)
    gold = frozenset(map(index, gold))
    if k < 0 or len(base) != len(scores):
        raise ValueError("expected nonnegative k and one base cut per session")
    if not gold or min(gold) < 0 or max(gold) >= len(scores):
        raise ValueError("gold must contain one or more valid session indices")

    low, current, high = [], [], []
    for i, (row, cut) in enumerate(zip(scores, base)):
        cut = index(cut)
        if not 0 <= cut < len(row) or not all(map(isfinite, row)):
            raise ValueError(f"invalid base cut or score row for session {i}")
        low.append((min(row), -i))
        current.append((row[cut], -i))
        high.append((max(row), -i))

    def blockers(keys, threshold):
        return sum(1 for i, key in enumerate(keys) if i not in gold and key > threshold)

    slack = k - len(gold)
    worst = min(low[i] for i in gold)
    start = min(current[i] for i in gold)
    best = min(high[i] for i in gold)

    # Move the threshold up to the next baseline evidence key or to best.
    # At each such point exactly 'promotions' evidence keys fall below it.
    thresholds = sorted(current[i] for i in gold if current[i] < best)
    thresholds.append(best)
    min_edits = None
    for promotions, threshold in enumerate(thresholds):
        if blockers(low, threshold) > slack:
            continue
        cost = promotions + max(0, blockers(current, threshold) - slack)
        if min_edits is None or cost < min_edits:
            min_edits = cost

    return {
        "min_edits": min_edits,
        "always": blockers(high, worst) <= slack,
        "promote_only": blockers(current, best) <= slack,
        "suppress_only": blockers(low, start) <= slack,
    }
