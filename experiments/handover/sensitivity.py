"""Post-hoc checks only. Never overwrite the registered results."""
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from functools import lru_cache
import json
from statistics import fmean

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import generate_world

from . import source
from .codec import APPROVED, PENDING, STALE, FAMILIES, PRIORITIES, schema, unpack
from .policy import arrivals, simulate
from .runner import MODEL, OUT, PAPER, save
from .scores import paired, score_all
from .witnesses import _analyze


def consistent(packet, mode):
    """Use the monotone profile revision implied by already stored verification checks."""
    case = unpack(packet, mode)
    if mode == "full" or case.family != FAMILIES[1]:
        return case
    _, names, scalars = schema(case.family)
    status = [x // 21 for x in packet[4+len(scalars):4+len(scalars)+len(names)]]
    assert names == ("legal_entity_profile", "bank_check", "tax_check")
    if status[0] not in (APPROVED, PENDING):
        return case
    regs = case.config.registers
    current = regs.legal_entity_profile
    floor = max(current.required,
                regs.bank_check_verified_against_legal_entity_profile + int(status[1] == STALE),
                regs.tax_check_verified_against_legal_entity_profile + int(status[2] == STALE))
    if current.required >= floor:
        return case
    mat = replace(current, required=floor)
    if status[0] == APPROVED:
        v = max(mat.received, floor)
        mat = replace(mat, received=v, approved=v)
    updated = replace(regs, legal_entity_profile=mat)
    return replace(case, config=replace(case.config, registers=updated))


class Supported:
    Situation = source.Situation
    chase = staticmethod(source.chase)

    @staticmethod
    @lru_cache(maxsize=16384)
    def receive(case, day, event):
        from .support import possible
        if not possible(case, event):
            raise ValueError("event not supported by planner or detour")
        return source.receive(case, day, event)


class Action(Supported):
    # Subsequent inputs can differ across cases but must agree between the two
    # replays. Intervening reports need not agree in this auxiliary comparison.
    action_only = True


def repeat(seed):
    world = generate_world(seed, 14)
    _, checkpoints, traces = source.run(world)
    assert all(len(day) == 1 for tape in traces.values() for day in tape.values())
    inbox, cutoffs, families = arrivals(world)
    ids = json.loads(MODEL.read_text(encoding="utf8"))["permutation_id"]
    modes = {name: name for name in ("base", "radix", "recent", "error", "full")}
    modes.update({name: PRIORITIES[i] for name, i in ids.items()})
    submissions, stats, cache = {}, {}, {}
    for name, mode in modes.items():
        if mode not in cache:
            before, a = simulate(inbox, cutoffs, mode, audit=True)
            after, b = simulate(inbox, cutoffs, mode, consistent, audit=True)
            assert a["sum_bytes"] == b["sum_bytes"]
            cache[mode] = before, after, a, b
        before, after, a, b = cache[mode]
        submissions[name] = after
        submissions["old_" + name] = before
        stats[name] = dict(before=a["inconsistent"], after=b["inconsistent"])
    scores = score_all(world, submissions, families)
    rows = [dict(seed=seed, policy=k, **stats[k], **{m: scores[k][m] for m in
                 ("transfer", "transfer_errors", "action_errors", "report_errors", "score")},
                 old_transfer=scores["old_" + k]["transfer"],
                 old_score=scores["old_" + k]["score"]) for k in modes]
    return rows, (seed, checkpoints, traces)


def check(pool, label, seeds):
    with (OUT / (label + ".csv")).open(encoding="utf8") as f:
        frozen = {(int(row["seed"]), row["policy"]): row for row in csv.DictReader(f)}
    rows, records, diffs = [], [], []
    for items, record in pool.map(repeat, seeds):
        records.append(record)
        for r in items:
            row = frozen[r["seed"], r["policy"]]
            for name in ("transfer", "score"):
                assert r["old_" + name] == float(row[name])
        rows.extend(items)
        by_policy = {r["policy"]: r["transfer"] for r in items}
        diffs.append(by_policy["learned"] - by_policy["radix"])
        if len(records) % 8 == 0:
            print(label, len(records), flush=True)
    with (OUT / (label + "_sensitivity.csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for name in by_policy:
        records_for_name = [r for r in rows if r["policy"] == name]
        summary[name] = {key: (fmean if key in ("score", "transfer") else sum)(
            r[key] for r in records_for_name) for key in
            ("before", "after", "transfer_errors", "action_errors", "report_errors",
             "score", "transfer")}
    save(label + "_projection", dict(policies=summary, paired=paired(diffs)))
    print(label, "projection complete", flush=True)
    for cls, key in ((Supported, "supported"), (Action, "action")):
        save(label + "_" + key, _analyze(records, cls))
        print(label, key, "complete", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8) as pool:
        check(pool, "paper", tuple(PAPER))
        check(pool, "fresh", range(541000, 541064))
