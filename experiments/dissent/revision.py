"""Post-hoc cross-project audit. Freeze and reuse the original choices."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean
from urllib.parse import urlsplit
import json

from .audit import execute, pending
from .bench import ACTIONS, compact, load, stream
from .learner import Cell, Pool, bits, vote
from .study import flat_train


def origin(row):
    paths = {"/".join(urlsplit(e["source"]).path.split("/")[1:3])
             for e in row["public_input"]["events"]}
    if len(paths) != 1:
        raise ValueError("mixed projects")
    return paths.pop()


def pending_pool(voter, rows, chosen):
    pool = Pool(len(ACTIONS), len(rows))
    for word, a in voter.items():
        pool.groups.setdefault(Cell(1 << a), set()).add(word)
    for i, row in enumerate(rows):
        pool.start(i, chosen[row["scenario_id"]])
        for event in stream(row):
            pool.event(i, event.intersection(voter))
    return pool


def offline_bound(pool, outcomes):
    """Clairvoyant minimum proof size for final singleton survival or death."""
    forced, edges = 0, set()
    for s in pool.groups:
        if s.possible.bit_count() != 1:
            raise ValueError("only for known assignments")
        label = next(bits(s.possible))
        mismatch = sum(1 << i for i, y in s.requires(label, pool.actions).items()
                       if y != outcomes[i])
        if mismatch:
            edges.add(mismatch)
        else:
            forced |= s.pending

    @lru_cache(None)
    def cover(todo):
        if not todo:
            return 0
        pivot = min(todo, key=int.bit_count)
        # Keep only distinct coverage patterns.
        residuals = {tuple(e for e in todo if not (e >> i & 1)) for i in bits(pivot)}
        return 1+min(cover(other) for other in residuals)

    return forced.bit_count()+cover(tuple(sorted(e for e in edges if not e & forced)))


def settle(pool, answers, strategy):
    if strategy == "all":
        for i, y in enumerate(answers):
            pool.receive(i, y)
        return len(answers)
    if strategy in ("forward", "backward", "contrast"):
        return len(execute(pool, answers, strategy))
    rng = Random(strategy)
    count = 0
    while pending(pool.groups):
        jobs = list(bits(pending(pool.groups)))
        if strategy == "coverage":
            i = max(jobs, key=lambda j: sum(s.pending >> j & 1 for s in pool.groups))
        else:
            i = rng.choice(jobs)
        pool.receive(i, answers[i])
        count += 1
    return count


def audit(voter, rows, chosen, flags, repeats):
    baseline = pending_pool(voter, rows, chosen)
    buf, flat = baseline.snapshot()
    answers = [flags[r["scenario_id"]] for r in rows]
    lower = offline_bound(baseline, answers)
    opened = {}
    reference = None
    for strategy in ("all", "forward", "backward", "contrast", "coverage", *range(repeats)):
        pool = Pool.resume(len(ACTIONS), len(rows), buf)
        opened[strategy] = settle(pool, answers, strategy)
        if strategy == "all":
            reference = pool.groups
            revision = pool.program()
        if reference != pool.groups or opened[strategy] < lower:
            raise AssertionError("inexact audit")
    if repeats:
        costs = [opened.pop(i) for i in range(repeats)]
        opened["random_mean"] = round(mean(costs), 4)
        opened["random_min"] = min(costs)
    return dict(queries=opened, offline_min=lower, survivors=len(revision),
                bytes_pooled=len(buf), bytes_flat=flat, terms=len(voter),
                groups=len(baseline.groups)), revision


def run(root, out):
    rows = load(root, "real_world")
    voter = json.loads((out/"program.json").read_bytes())
    original = json.loads((out/"predictions.json").read_bytes())["real_world"]
    chosen = {sid: p["cells"] for sid, p in original.items()}
    # Only the environment evaluates the prediction. This is a secondary
    # analysis on a split whose initial scores were already inspected.
    gold = {r["scenario_id"]: ACTIONS.index(r["expected_memory_operation"])
            for r in load(root, "real_world", True)}
    receipts = {sid: int(chosen[sid] == gold[sid]) for sid in chosen}
    full, _ = audit(voter, rows, chosen, receipts, 64)
    folds, total = [], Counter()
    for name in sorted({origin(r) for r in rows}):
        train = [r for r in rows if origin(r) != name]
        test = [r for r in rows if origin(r) == name]
        costs, revised = audit(voter, train, chosen, receipts, 0)
        # Additional words are proposed by the same elimination algorithm,
        # on the training projects only. Old voters may only be removed.
        expansion = flat_train(train, chosen, receipts)
        new = {w: a for w, a in expansion.items() if w not in voter}
        combined = dict(revised, **new)
        stats = Counter()
        for r in test:
            sid = r["scenario_id"]
            words = tuple(stream(r))
            old = chosen[sid] == gold[sid]
            stats.update(cases=1, original=int(old), default=int(gold[sid] == 0))
            for key, model in (("revised", revised), ("expanded", combined)):
                action = vote(model, words)
                ok = action == gold[sid]
                stats.update({key: int(ok), key+"_fix": int(ok and not old),
                              key+"_loss": int(old and not ok),
                              key+"_nondefault": int(action != 0)})
        folds.append(dict(held_out=name, audit=costs, new_terms=len(new),
                          program_bytes=len(compact(combined)), scores=stats))
        total.update(stats)
    return dict(exploratory=True, old_only=full, leave_one_repository_out=folds,
                transferred=total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data = json.dumps(run(args.data, args.out), sort_keys=True, indent=2)+"\n"
    if args.save:
        Path(__file__).with_suffix(".json").write_text(data, encoding="utf8")
    print(data, end="")
