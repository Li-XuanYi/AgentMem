"""K1 event rules learned from matched histories and terminal outcomes."""
from math import fsum


VERBS = ("goto", "pickup", "open")
RULES = (0, 1, 2, 4, 8)
SKIP = ("active_skip", "sham_skip")
FULL = SKIP + ("active_keep", "sham_keep")


def _steps(row, arms):
    return sum(row[arm]["steps"] for arm in arms)


def _prefix(rows, budget):
    for index, row in enumerate(rows):
        budget -= _steps(row, FULL)
        if budget < 0:
            return rows[:index]
    return rows


def _loss(method, rows, rule):
    if method in ("direct", "direct_budget"):
        # The two decisions share a rule, but each history has its own mask.
        return -fsum(
            row[skip if row[skip]["mask"] & rule else keep]["reward"]
            for row in rows
            for skip, keep in (("active_skip", "active_keep"), ("sham_skip", "sham_keep"))
        )

    total = 0
    for row in rows:
        active = row["active_skip"]
        a = bool(active["mask"] & rule) - active["success"]
        if method == "single":
            total += abs(a)
            continue
        sham = row["sham_skip"]
        s = bool(sham["mask"] & rule) - sham["success"]
        total += abs(a - s) if method == "paired" else abs(a) + abs(s)
    return total


def _choose(losses):
    best = min(losses.values())
    winners = [int(rule) for rule, value in losses.items() if value - best <= 1e-12]
    return winners[0] if len(winners) == 1 else 0


def fit(rows):
    """Fit one rule per verb, charging for all sampled arms before filtering.

    Each loss table uses stringified bits for JSON. Direct methods minimize
    negative total reward. Counts refer to sampled rows, even for single.
    """
    rows = sorted(rows, key=lambda row: row["seed"])
    budget = sum(_steps(row, SKIP) for row in rows)
    models = {"hand": dict(goto=1, pickup=2, open=4)}
    losses = {}
    costs = {"hand": dict(steps=0, pairs=0, clean_pairs=0, clean_by_verb=dict.fromkeys(VERBS, 0))}
    for method, samples, arms in (
        ("paired", rows, SKIP),
        ("single", rows, ("active_skip",)),
        ("independent", rows, SKIP),
        ("direct", rows, FULL),
        ("direct_budget", _prefix(rows, budget), FULL),
    ):
        groups = {verb: [] for verb in VERBS}
        for row in samples:
            if row["clean"]:
                groups[row["verb"]].append(row)
        counts = {verb: len(group) for verb, group in groups.items()}
        costs[method] = dict(
            steps=sum(_steps(row, arms) for row in samples), pairs=len(samples),
            clean_pairs=sum(counts.values()), clean_by_verb=counts,
        )
        losses[method] = {
            verb: {str(rule): _loss(method, group, rule) for rule in RULES}
            for verb, group in groups.items()
        }
        models[method] = {verb: _choose(table) for verb, table in losses[method].items()}
    return dict(models=models, losses=losses, costs=costs)
