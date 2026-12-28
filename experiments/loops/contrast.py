"""K1 contrasts for matched active and sham histories at a single handoff."""
from collections import defaultdict
from statistics import fmean


def contrast(row):
    """Compare skipping B with keeping B under each history."""
    a_skip, a_keep = row["active_skip"], row["active_keep"]
    s_skip, s_keep = row["sham_skip"], row["sham_keep"]
    da = a_skip["reward"] - a_keep["reward"]
    ds = s_skip["reward"] - s_keep["reward"]
    flip = da > 0 > ds
    reverse = ds > 0 > da
    # A fixed action loses the smaller margin on one of two equiprobable
    # histories when their preferences conflict. This avoids cancellation.
    value = min(abs(da), abs(ds)) / 2 if flip or reverse else 0.0
    success_flip = (
        a_skip["success"] == 1 and s_skip["success"] == 0
        and a_keep["success"] == 1 and s_keep["success"] == 1
    )
    return dict(da=da, ds=ds, interaction=da - ds, flip=flip, reverse=reverse,
                value=value, success_flip=success_flip)


def _stats(items):
    return dict(
        n=len(items),
        flip=sum(item["flip"] for item in items),
        reverse=sum(item["reverse"] for item in items),
        success_flip=sum(item["success_flip"] for item in items),
        mean_value=fmean(item["value"] for item in items) if items else None,
        max_gap=max((item["gap"] for item in items), default=None),
        max_flip_gap=max((item["gap"] for item in items if item["flip"]), default=None),
    )


def summarize(rows):
    """Count pairs, with gap thresholds and verb/operation groups on clean targets.

    max_flip_gap includes only forward reward flips. Missing maxima and means
    are None so an absent observation remains distinct from an observed zero.
    """
    groups = {name: [] for name in ("all", "clean", "clean_same", "clean_other")}
    by_verb = defaultdict(list)
    by_op = defaultdict(list)
    by_verb_op = defaultdict(lambda: defaultdict(list))
    for row in rows:
        item = dict(contrast(row), gap=row["gap"])
        groups["all"].append(item)
        if not row["clean"]:
            continue
        groups["clean"].append(item)
        if not row["same"]:
            groups["clean_other"].append(item)
            continue
        groups["clean_same"].append(item)
        verb, op = row["verb"], row["op"]
        by_verb[verb].append(item)
        by_op[op].append(item)
        by_verb_op[verb][op].append(item)

    report = {name: _stats(items) for name, items in groups.items()}
    for gap in (16, 32, 64):
        report[f"clean_same_gap{gap}"] = _stats([
            item for item in groups["clean_same"] if item["gap"] >= gap
        ])
    report["by_verb"] = {verb: _stats(items) for verb, items in by_verb.items()}
    report["by_op"] = {op: _stats(items) for op, items in by_op.items()}
    report["by_verb_op"] = {
        verb: {op: _stats(items) for op, items in operations.items()}
        for verb, operations in by_verb_op.items()
    }
    return report
