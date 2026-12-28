"""J2 evaluation on completed submissions and inference over paired streams."""

from collections import Counter
from itertools import product
from math import fsum, isfinite
from random import Random
from statistics import fmean, quantiles


TRANSFER_FAMILIES = {"payment_cleanup", "risk_audit"}


def _reason_key(reason):
    # Execution errors end in a source-event id. Count the error type only.
    axis, _, detail = reason.partition("::")
    return f"reason_{axis}_{detail.partition(':')[0]}"


def _summarize(run, families):
    days = list(run.daily.values())
    metrics = {f"day_{day.day:02d}": day.active_day_score for day in days}
    metrics.update(
        score=fmean(day.active_day_score for day in days),
        action_macro=fmean(day.action_score for day in days),
        report_macro=fmean(day.report_score for day in days),
    )
    reasons = Counter()
    for reason, count in run.reasons.items():
        reasons[_reason_key(reason)] += count

    # Keep stable cell identities for paired repairs and harms. The official
    # report axis is graded per field, but exactness requires every field.
    action, transfer, report = {}, {}, {}
    for day in days:
        for cell in day.cells:
            key = (cell.day, cell.obligation_id)
            report[key] = int(cell.report_ok == 1.0)
            if cell.due:
                action[key] = cell.exec_ok
                if families[cell.obligation_id] in TRANSFER_FAMILIES:
                    transfer[key] = cell.exec_ok
                    for reason in cell.reasons:
                        if reason.startswith("execution::"):
                            reasons["transfer_" + _reason_key(reason)] += 1
    if not transfer:
        raise ValueError("stream has no due payment or risk cells")
    metrics.update(
        transfer=fmean(transfer.values()),
        transfer_due=len(transfer),
        transfer_errors=sum(value < 1 for value in transfer.values()),
        action=fmean(action.values()),
        due=len(action),
        action_errors=sum(value < 1 for value in action.values()),
        report_exact=fmean(report.values()),
        report_rows=len(report),
        report_errors=len(report) - sum(report.values()),
    )
    metrics.update(reasons)
    return metrics, {"transfer": transfer, "action": action, "report": report}


def score_all(world, submissions, families: dict[str, str]) -> dict[str, dict[str, float]]:
    """Run the upstream scorer once per distinct output, scoped to this world.

    Reasons are sparse counts. Repairs/harms count case-days improved/worsened
    on each axis, relative to the same case-day of the named comparator.
    """
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
        score_run,
    )

    cache, scored = {}, {}
    for name, days in submissions.items():
        key = tuple(sorted(days.items()))
        if key not in cache:
            cache[key] = _summarize(score_run(world, days), families)
        scored[name] = cache[key]

    output = {}
    for name, (metrics, axes) in scored.items():
        row = metrics.copy()
        for baseline in ("base", "radix"):
            for axis, cells in axes.items():
                reference = scored[baseline][1][axis]
                row[f"{axis}_repairs_vs_{baseline}"] = sum(
                    value > reference[key] for key, value in cells.items()
                )
                row[f"{axis}_harms_vs_{baseline}"] = sum(
                    value < reference[key] for key, value in cells.items()
                )
        output[name] = row
    return output


def paired(diffs: list[float]) -> dict[str, float]:
    """Two-sided paired sign flips and a 95% percentile CI on the stream mean.

    Each input is learned minus radix for one stream. Zeros are redundant for
    the sign flips but remain in the effect estimate and bootstrap population.
    """
    if not diffs or not all(isfinite(x) for x in diffs):
        raise ValueError("expected one finite difference per stream")
    active = [x for x in diffs if x != 0]
    k = len(active)
    observed = abs(fsum(active))
    exact = k <= 16
    draws = 2**k if exact else 100_000
    if exact:
        flips = product(*((x, -x) for x in active))
    else:
        rng = Random(1646)
        flips = ((x if rng.getrandbits(1) else -x for x in active) for _ in range(draws))
    extreme = sum(abs(fsum(values)) >= observed for values in flips)
    p = extreme / draws if exact else (extreme + 1) / (draws + 1)

    bootstrap = Random(1647)
    samples = [fmean(bootstrap.choices(diffs, k=len(diffs))) for _ in range(10_000)]
    cuts = quantiles(samples, n=40, method="inclusive")
    mean = fmean(diffs)
    wins = sum(x > 0 for x in active)
    return dict(
        n=len(diffs), nonzero=k, wins=wins, ties=len(diffs) - k, losses=k - wins,
        mean=mean, p=p, exact=int(exact), draws=draws,
        ci_low=cuts[0], ci_high=cuts[-1], won=int(mean > 0 and p < 0.05),
    )
